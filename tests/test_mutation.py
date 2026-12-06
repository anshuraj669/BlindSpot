"""Mutation testing: a renderer that draws the wrong data must fail its family's pixel verifier."""

from blindspot import mutation

KNOWN_GAPS = "known gap"   # mutants we document as not caught (cell/line amounts are not OCR-checked)


def test_verifiers_kill_every_renderer_mutant():
    res = mutation.run(n_scenes=6, seed=1)
    assert all(ok == n for ok, n in res["clean"].values()), res["clean"]
    rows = [r for r in res["rows"] if KNOWN_GAPS not in r["mutant"]]
    assert {r["family"] for r in rows} == set(mutation.MUTANTS)
    survivors = {f"{r['family']}/{r['mutant']}": r["survivors"] for r in rows if r["survivors"]}
    assert not survivors, survivors


def test_chart_verifier_checks_scene_truth_not_renderer_record():
    res = mutation.run(n_scenes=4, seed=2, families=["charts"])
    assert all(r["killed"] == r["applied"] > 0 for r in res["rows"])
