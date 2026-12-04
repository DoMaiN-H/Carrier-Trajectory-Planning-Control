from dataclasses import FrozenInstanceError, astuple, replace

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from cts_sim.config import (
    SeaState, load_civil_motion_observations, load_deck_motion, load_sea_states,
    load_wave_elevation, load_wave_protocol, load_wave_test_seeds, motion_samples_si,
)
from cts_sim.environment import DeckState, M_dir, M_uni
from cts_sim.environment.wave_deck import carrier_rao_natural_frequencies
from cts_sim.environment.frames import (
    SurfaceFrame, body_to_deck, deck_to_body, effective_acceleration, right_aft_to_body, rotation_id,
)
from cts_sim.environment.geometry import (
    Scene, check_wheel_tracks, place_discs, place_polygon, polygon_disc_cover, trajectory_swept_area,
)


def test_config_units_and_immutable_overrides():
    sea = load_sea_states()[4]
    assert sea == SeaState(2.0, 5.1)
    assert sea.with_overrides(height=1.25) == SeaState(1.25, 5.1)
    assert sea.height == 2
    with pytest.raises(ValueError):
        sea.with_overrides(period=0)
    observed = load_civil_motion_observations()
    raw = np.asarray(observed["records"][0]["samples"])
    values = motion_samples_si(raw, observed["column_names"])
    np.testing.assert_allclose(values[:, :2], np.deg2rad(raw[:, :2]), atol=0, rtol=0)
    np.testing.assert_array_equal(values[:, 2], raw[:, 2])


def test_m_uni_all_twelve_archived_series():
    seas = load_sea_states()
    seeds = load_wave_test_seeds()["sea_states"]
    waves = load_wave_elevation()
    decks = load_deck_motion()
    archived_waves = {item["id"]: item for item in waves["series"]}
    angular = [i for i, name in enumerate(decks["columns"]) if "deg" in name.split("_")]
    assert len(archived_waves) == len(decks["series"]) == 12
    for item in decks["series"]:
        level = item["source_level"]
        seed = seeds[str(level)][item["id"].split("_")[1]]
        assert item["phase_seed"] == archived_waves[item["id"]]["phase_seed"] == seed
        times, samples = M_uni(seas[level], seed).sample_grid()
        np.testing.assert_array_equal(times, np.arange(2400) * 0.25)
        samples[:, angular] = np.rad2deg(samples[:, angular])
        assert np.max(np.abs(samples[:, 0] - archived_waves[item["id"]]["elevation_m"])) < 1e-6
        reference = np.asarray(item["samples"])
        assert np.max(np.abs(samples[:, 0] - reference[:, 0])) < 1e-6
        assert np.max(np.abs(samples[:, 1:] - reference[:, 1:])) < 1e-7


@pytest.mark.parametrize("replicate", ["r1", "r2"])
def test_directional_rms_and_correlation_reversal(replicate):
    seas = load_sea_states()
    seeds = load_wave_test_seeds()["sea_states"]
    rms_by_level = []
    for level in (3, 4, 5, 6):
        samples = [M_dir(seas[level], seeds[str(level)][replicate], np.deg2rad(chi)).sample_grid()[1]
                   for chi in (45, -45)]
        np.testing.assert_array_equal(samples[0][:, [0, 1, 4, 7]], samples[1][:, [0, 1, 4, 7]])
        maxima = (2.5, 1.5, 1.0) if level <= 5 else (4.0, 2.0, 1.5)
        rms_by_heading = []
        for direction, signal in zip((1, -1), samples):
            rms = np.sqrt(np.mean(signal[:, [2, 3, 4]]**2, axis=0))
            rms[:2] = np.rad2deg(rms[:2])
            assert np.all((0 < rms) & (rms < maxima))
            assert direction * np.corrcoef(signal[:, 8], signal[:, 9])[0, 1] > 0
            rms_by_heading.append(rms)
        rms_by_level.append(rms_by_heading)
    assert np.all(np.diff(rms_by_level, axis=0) > 0)


def test_carrier_rao_physics_encounter_shift_and_legacy_fallback():
    protocol = load_wave_protocol().dir
    assert protocol.model_type == "carrier_rao"
    beam = np.sqrt(0.85) * 30.5
    length = np.sqrt(0.85) * 265.0
    expected = np.sqrt([
        9.81 * 4.2 / (1.10 * (0.33 * beam)**2),
        9.81 * 431.2 / (2.0 * (0.24 * length)**2),
        1025.0 * 9.81 * length * beam / (1.80 * 7.0e7),
    ])
    np.testing.assert_allclose(carrier_rao_natural_frequencies(protocol), expected, rtol=1e-14)

    sea, seed = load_sea_states()[5], load_wave_test_seeds()["sea_states"]["5"]["r1"]
    stationary = replace(protocol, ship_speed_m_s=0.0)
    for angle in (0, 45, 90):
        chi = np.deg2rad(angle)
        still, moving = (M_dir(sea, seed, chi, protocol=config).sample_grid()[1]
                         for config in (stationary, protocol))
        for samples in (still, moving):
            # A single Rayleigh realization need only match the configured Hs in expectation.
            assert 4 * np.std(samples[:, 0]) == pytest.approx(sea.height, rel=0.10)
        if angle < 90:
            assert np.std(moving[:, 4]) / np.std(moving[:, 1]) > np.std(still[:, 4]) / np.std(still[:, 1])
        else:
            np.testing.assert_array_equal(still, moving)

    chi = np.deg2rad(135)
    following = M_dir(sea, seed, chi, protocol=protocol)
    below_cutoff = 1 + 4 * protocol.ship_speed_m_s * np.cos(chi) / protocol.gravity_m_s2 * following.omega > 1e-6
    assert np.isfinite(following.sample_grid()[1]).all()
    assert np.isfinite(following.derivatives).all()
    assert np.any(following.derivatives[below_cutoff, 0, 0] != 0)
    assert np.any(~below_cutoff)
    np.testing.assert_array_equal(following.derivatives[~below_cutoff], 0)

    legacy = replace(protocol, model_type="empirical_legacy")
    legacy_a = M_dir(sea, seed, np.pi / 4, protocol=legacy).sample_grid()[1]
    legacy_b = M_dir(sea, seed, np.pi / 4, protocol=legacy).sample_grid()[1]
    np.testing.assert_array_equal(legacy_a, legacy_b)
    assert not np.array_equal(legacy_a, M_dir(sea, seed, np.pi / 4).sample_grid()[1])


def test_exact_interpolation_periodicity_and_channel_isolation():
    sea = SeaState(4.4, 7.5)
    full = M_dir(sea, 20261721, np.pi / 4)
    rng = np.random.default_rng(321)
    times = np.r_[[-0.006, 0, 899.998, 900, 900.006], rng.uniform(0, 900, 96)]
    exact = np.array([astuple(full.evaluate_exact(t)) for t in times])
    np.testing.assert_allclose(full.sample_at(times), exact, rtol=0, atol=1e-8)
    np.testing.assert_allclose(full.sample_at(times + full.period), exact, rtol=0, atol=1e-8)
    for column, channel in enumerate(("heave", "roll", "pitch")):
        isolated = M_dir(sea, 20261721, np.pi / 4, active_channels=(channel,))
        selected = [column, column + 3, column + 6]
        omitted = [i for i in range(9) if i not in selected]
        state = isolated.sample_at(times)
        np.testing.assert_array_equal(state[:, selected], full.sample_at(times)[:, selected])
        np.testing.assert_array_equal(state[:, omitted], 0)
    with pytest.raises(FrozenInstanceError):
        full.evaluate(3).phi = 1.0
    with pytest.raises(FrozenInstanceError):
        full.active_channels = frozenset()


def test_frames_against_inertial_finite_difference():
    frame = SurfaceFrame((4, -2, -3), (1, 2, 3))
    trajectory = M_dir(SeaState(2.3, 5.5), 412, 0.4)
    t, h = 22.137, 0.0005
    r = frame.lever_arm((7, 4), 0.55)
    np.testing.assert_array_equal(r, [3, 6, 3.55])
    v = np.array((0.3, -0.2, 0.0))

    def inertial(offset):
        return frame.deck_to_inertial(r + v * offset, trajectory.evaluate_exact(t + offset))

    acceleration = (inertial(-h) - 2 * inertial(0) + inertial(h)) / h**2
    deck = trajectory.evaluate_exact(t)
    finite_difference = rotation_id(deck.phi, deck.theta).T @ (np.array([0, 0, -9.81]) - acceleration)
    np.testing.assert_allclose(effective_acceleration(r, v, deck), finite_difference, rtol=0, atol=1e-6)
    np.testing.assert_allclose(frame.inertial_to_deck(inertial(0), deck), r, atol=1e-12)
    point = np.array((3.0, 2.0, 0.5))
    np.testing.assert_allclose(deck_to_body(body_to_deck(point, r, 0.7), r, 0.7), point, atol=1e-12)
    np.testing.assert_array_equal(right_aft_to_body([(2, 1), (-3, 6)], 4), [(3, -2), (-2, 3)])


def test_small_angle_vertical_acceleration():
    r = np.array((5.0, -2.0, 4.0))
    state = DeckState(phi=1e-6, theta=-2e-6, ddz=0.14, ddphi=0.11, ddtheta=-0.17)
    result = effective_acceleration(r, np.zeros(3), state)
    expected = -9.81 - state.ddz - state.ddphi * r[1] + state.ddtheta * r[0]
    assert result[2] == pytest.approx(expected, abs=1e-9)


def test_eight_disc_coverage_for_synthetic_footprints():
    trailer = Polygon([(-5, -1), (-1, -2), (1, -2), (5, -0.6), (5, 0.6),
                       (1, 2), (-1, 2), (-5, 1)])
    tractor = box(-1, -0.7, 3, 0.7)
    all_discs = []
    for polygon, cuts in ((trailer, (-3, -1, 0, 1, 3)), (tractor, (1,))):
        discs = polygon_disc_cover(polygon, cuts)
        all_discs.extend(discs)
        for disc, (a, b) in zip(discs, zip((polygon.bounds[0], *cuts), (*cuts, polygon.bounds[2]))):
            piece = polygon.intersection(box(a, polygon.bounds[1], b, polygon.bounds[3]))
            corners = np.asarray(piece.convex_hull.exterior.coords)
            assert np.max(np.linalg.norm(corners - (disc.x, disc.y), axis=1)) <= disc.radius
    assert len(all_discs) == 8
    transformed = place_discs(all_discs, (4, 6), np.pi / 2)
    assert transformed[0].x == pytest.approx(4 - all_discs[0].y)
    assert transformed[0].y == pytest.approx(6 + all_discs[0].x)


def test_two_layer_collision_and_track_containment():
    surface = Polygon([(0, 0), (14, 0), (14, 12), (9, 12), (9, 7), (5, 7), (5, 12), (0, 12)])
    scene = Scene(surface, box(7, 2, 8, 3))
    body = box(-2, -0.5, 2, 0.5)
    overhang = place_polygon(body, (1, 4), 0)
    assert scene.check((overhang,), ((1, 3), (1, 5))).feasible
    collision = scene.check((place_polygon(body, (6, 2.5), 0),), ((6, 3), (6, 4)))
    assert collision.solid_collision and not collision.deck_violation
    outside = scene.check((overhang,), ((0.25, 4), (1, 5)))
    assert outside.deck_violation and not outside.solid_collision
    assert check_wheel_tracks(scene, (((2, 9), (2, 10)), ((12, 9),)))
    assert not check_wheel_tracks(scene, (((2, 9), (12, 9)),))
    assert trajectory_swept_area((body, place_polygon(body, (1, 0), 0))) == 5.0


def test_sdf_accuracy_and_conservative_small_obstacle_screening():
    scene = Scene(box(0, 0, 16, 16), box(8, 8, 10, 10).union(box(3.045, 3.045, 3.051, 3.051)))
    resolution = 0.1
    sdf = scene.sdf(resolution)
    assert sdf.lookup((7, 7)) == pytest.approx(np.sqrt(2), abs=resolution)
    assert sdf.lookup((9, 9)) == pytest.approx(-1, abs=resolution * 1.1)
    assert sdf.lookup((2, 7), layer="edge") == pytest.approx(2, abs=resolution)
    assert sdf.lookup((-1, 1), layer="edge") < 0
    body = box(-0.01, -0.01, 0.01, 0.01)
    discs = polygon_disc_cover(body)
    at_obstacle = (3.048, 3.048)
    assert not sdf.confirms_solid_clearance(place_discs(discs, at_obstacle, 0), 0.0)
    assert sdf.confirms_solid_clearance(place_discs(discs, (5, 5), 0))
