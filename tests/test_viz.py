from pathlib import Path

from src.student_performance.data import load_data, add_targets
from src.student_performance.viz import make_all_figures


def test_make_all_figures_creates_pngs(tmp_path: Path) -> None:
    # Load + prepare small pipeline
    csv_path = Path(__file__).resolve().parents[1] / "data" / "StudentsPerformance_clean.csv"
    df = load_data(str(csv_path))
    df = add_targets(df, pass_threshold=60.0)

    out_dir = tmp_path / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    make_all_figures(df, out_dir)

    # Check at least 1 png created
    pngs = list(out_dir.glob("*.png"))
    assert len(pngs) > 0
