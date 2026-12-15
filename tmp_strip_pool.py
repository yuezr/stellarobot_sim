import re

p = "src/stella_reorientation/tasks/tip_spin/mdp/events.py"
s = open(p).read()

# 1) drop lru_cache import line
s = s.replace("from functools import lru_cache\n\n", "")

# 2) drop grasp_pool import block
old_imp = (
    "from stella_reorientation.tasks.tip_spin.mdp.grasp_pool import (\n"
    "  ACTUATED_QPOS_IDX,\n"
    "  load_grasp_pool,\n"
    ")\n"
)
assert old_imp in s, "grasp import block not found"
s = s.replace(old_imp, "")

# 3) remove _load_pool_cached function (up to the next def)
m = re.search(r"\n\ndef _load_pool_cached\(.*?(?=\n\ndef reset_from_grasp_pool)", s, re.S)
assert m, "cached func not found"
s = s[: m.start()] + s[m.end() :]

# 4) remove reset_from_grasp_pool (runs to EOF; it is the last function)
m2 = re.search(r"\n\ndef reset_from_grasp_pool\(.*(?:\Z|$)", s, re.S)
assert m2, "reset func not found"
s = s[: m2.start()] + s[m2.end() :].rstrip() + "\n"

open(p, "w").write(s)
print("events.py written:", len(s), "chars")