import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import boundary_tolerance_report as R  # noqa: E402


def _res(status="COMPLETE"):
    rows = lambda base: [{"tau_px": t, "bf1": base + 0.02 * (t - 2), "boundary_precision": base + 0.03 * (t - 2), "boundary_recall": base + 0.01 * (t - 2),
                          "delta_bf1_pp_vs_ref": 2.0 * (t - 2)} for t in (2, 3, 4, 5)]
    return {"status": status, "reference_tau_px": 2, "results": [
        {"dataset": "DSIFN-CD", "split": "test", "n_images": 48, "rows": rows(0.40)},
        {"dataset": "LEVIR-CD+", "split": "validation", "n_images": 5568, "rows": rows(0.80)}]}


def test_renders_tables_and_figures_from_a_complete_result(tmp_path):
    p = tmp_path / "r.json"; p.write_text(json.dumps(_res()))
    assert R.main([str(p), "--out", str(tmp_path / "o")]) == 0
    tex = (tmp_path / "o" / "orbit_boundary_tolerance_tables.tex").read_text()
    assert "LEVIR-CD+ (Val)" in tex and "40.00" in tex and "46.00" in tex and "\\textbf" not in tex      # no emphasis on a 'best' tolerance
    for f in ("figure_A_bf1_vs_tolerance.pdf", "figure_B_bf1_change_vs_tau2.pdf", "bf1_vs_tau.csv"):
        assert (tmp_path / "o" / f).exists()


def test_never_renders_without_measured_results(tmp_path):
    for res in ({"status": "BLOCKED_SOURCE_CODE_UNAVAILABLE", "results": []}, _res("BLOCKED")):
        p = tmp_path / "b.json"; p.write_text(json.dumps(res))
        assert R.main([str(p), "--out", str(tmp_path / "none")]) == 2
    assert not (tmp_path / "none").exists()
