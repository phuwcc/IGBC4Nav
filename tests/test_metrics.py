import pandas as pd
import pytest

from clarify_nav.metrics import bootstrap_ci, mcnemar_exact, paired_bootstrap, summarize, wilson_ci


def test_summarize():
    df = pd.DataFrame(
        [
            dict(
                case_type="ambiguous",
                correct=1,
                wrong=0,
                acted=1,
                turns=1,
                first_turn=1,
                asked=1,
                cand_recall=1,
            ),
            dict(
                case_type="ambiguous",
                correct=0,
                wrong=1,
                acted=1,
                turns=2,
                first_turn=0,
                asked=1,
                cand_recall=1,
            ),
            dict(
                case_type="clear",
                correct=1,
                wrong=0,
                acted=1,
                turns=1,
                first_turn=1,
                asked=1,
                cand_recall=1,
            ),
            dict(
                case_type="no_match",
                correct=0,
                wrong=1,
                acted=1,
                turns=0,
                first_turn=0,
                asked=0,
                cand_recall=0,
            ),
        ]
    )
    s = summarize(df)
    assert s["goal_accuracy"] == pytest.approx(2 / 3)
    assert s["false_act_rate"] == 1.0
    assert s["first_turn_res"] == 0.5
    assert s["redundant_ask_rate"] == 1.0
    assert s["turns"] == 1.0


def test_bootstrap_and_mcnemar():
    m, lo, hi = bootstrap_ci([1, 0, 1, 1, 0, 1], n_boot=2000)
    assert lo <= m <= hi
    d, lo, hi = paired_bootstrap([1, 1, 1], [0, 0, 0], n_boot=500)
    assert d == lo == hi == 1.0
    b, c, p = mcnemar_exact([1, 1, 1, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0, 0])
    assert (b, c) == (6, 0) and p == pytest.approx(0.03125)
    lo, hi = wilson_ci(5, 10)
    assert lo < 0.5 < hi
