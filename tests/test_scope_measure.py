"""drums_tasks.scope_measure: the measured expect_only sets, from recorded children (offline)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from drums_tasks import scope_measure as M  # noqa: E402

H = "/home/user"


def kid(name, changed=(), created=(), deleted=(), mode="expect_only", ran=True, diff=None):
    k = {"name": name, "ran": ran, "mode": mode, "changed": list(changed), "created": list(created), "deleted": list(deleted)}
    k["diff"] = diff or {"changed": len(changed), "created": len(created), "deleted": len(deleted)}
    return k


def rec(tid, allow, *kids, family="files_rename"):
    return {"id": tid, "family": family, "allow": allow, "children": list(kids)}


TAGS = f"{H}/.local/share/nautilus/tags/meta.db-wal"
RECENT = f"{H}/.local/share/recently-used.xbel"


def test_noop_churn_and_repeated_oracle_side_effects_are_ignored_single_ones_are_listed():
    recs = [
        rec("t1", [f"{H}/Desktop/a/*"], kid("noop0", created=[TAGS]), kid("noop1"),
            kid("oracle0", changed=[f"{H}/Desktop/a/x.txt", RECENT]), kid("oracle1", created=[f"{H}/Desktop/a/y.txt"])),
        rec("t2", [f"{H}/Desktop/b/*"], kid("noop0"), kid("noop1"),
            kid("oracle0", changed=[RECENT], created=[f"{H}/.config/odd/once.ini"]), kid("oracle1")),
    ]
    s = M.aggregate(recs)["files_rename"]
    assert s["ignore"] == ["~/.local/share/nautilus/tags/meta.db-wal", "~/.local/share/recently-used.xbel"]
    assert s["unexplained"] == ["~/.config/odd/once.ini"]            # one task only: read by a person, not ignored
    assert (s["tasks"], s["children"], s["unusable"], s["truncated"]) == (2, 8, 0, False)


def test_a_child_whose_list_was_cut_marks_the_family_truncated_and_bad_children_are_not_used():
    many = [f"{H}/Desktop/f{i}" for i in range(50)]
    recs = [rec("t1", [], kid("noop0", created=many), kid("oracle0", mode=None, changed=[f"{H}/x"]),
                kid("oracle1", ran=False)),
            {"id": "t2", "family": "files_rename", "allow": [], "setup_error": "Overloaded"}]
    s = M.aggregate(recs)["files_rename"]
    assert s["truncated"] is True
    assert s["unusable"] == 3                                          # an older drumsd's child, an unrun check, a setup
    assert "~/x" not in s["ignore"] + s["unexplained"]


def test_measuring_lists_every_change_and_drops_the_rules():
    t = {"id": "x", "evaluator": {"func": "drums_verifier", "scope": {"roots": ["/a"], "allow": ["/a/*"], "manifest": {}}},
         "drums_rules": {"scope": "expect_only"}}
    m = M.measuring(t)
    assert m["evaluator"]["scope"] == {"mode": "expect_only", "expected": [], "roots": ["~"]}
    assert "drums_rules" not in m and t["evaluator"]["scope"]["roots"] == ["/a"]   # the task itself is unchanged
    assert M.home_rel(f"{H}/.cache/x") == "~/.cache/x" and M.home_rel("/tmp/x") == "/tmp/x"
