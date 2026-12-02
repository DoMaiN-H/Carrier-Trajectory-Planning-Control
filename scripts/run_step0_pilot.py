"""CLI entrypoint for Section 9.1 Step 0 Pilot gate & V1/V2/M0 validation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cts_sim.config import ROOT
from cts_sim.experiments.pilot_step0 import run_step0_pilot


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Section 9.1 Step 0 Pilot gate and V1/V2/M0 checks.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "step0_pilot")
    parser.add_argument("--lang", choices=["zh", "en"], default="zh")
    args = parser.parse_args()

    report = run_step0_pilot(output_dir=args.output_dir, lang=args.lang)

    print("=== Step 0 Pilot Gate Summary ===")
    print(f"V1 kinematics check      : {'PASS' if report['v1_kinematics']['passed'] else 'FAIL'} "
          f"(delta_lim={report['v1_kinematics']['delta_lim_deg']:.3f} deg)")
    print(f"V2 yaw dynamics check    : {'PASS' if report['v2_yaw_dynamics']['passed'] else 'FAIL'} "
          f"(SS4-6 max |beta|={report['v2_yaw_dynamics']['max_abs_beta_deg_by_ss']})")
    print(f"M0 static weight share   : tractor={report['m0_static_loads']['tractor_share_pct']:.2f}% "
          f"(rear={report['m0_static_loads']['tractor_rear_share_pct']:.2f}%), "
          f"aircraft_main={report['m0_static_loads']['aircraft_main_share_pct']:.2f}%")
    s1 = report["s1_geometry"]
    print(f"S1 dual-corridor geometry: port={s1['port_fwd_arc_m']:.2f} m (tot {s1['port_total_arc_m']:.2f} m), "
          f"stbd={s1['starboard_fwd_arc_m']:.2f} m (diff +{s1['forward_arc_diff_pct']:.2f}%), "
          f"min_solid={s1['min_solid_clearance_m']:.2f} m, min_edge={s1['min_deck_edge_margin_m']:.2f} m")
    print(f"S3 CVN-78 T03->P07       : feasible={report['s3_geometry']['feasible']}, "
          f"solid={report['s3_geometry']['min_solid_clearance_m']:.2f} m, "
          f"edge={report['s3_geometry']['min_deck_edge_margin_m']:.2f} m")
    print(f"S1 chi=+-45 risk flip    : {report['corridor_flip_verified']} "
          f"(SS4-SS6 port>stbd at +45 and stbd>port at -45)")
    print(f"Artifacts saved to       : {args.output_dir}")


if __name__ == "__main__":
    main()
