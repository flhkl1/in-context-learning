"""Learner data drawn from ALL skill combinations (learner+retriever+val+test), same size (6000) and
mode as make_data.py; new seed so no eval query is reused. Composites as for learner/retriever."""
import sys
from icl_retrieval.tasks import enumerate_tasks, make_queries, split_tasks, write_jsonl
out = sys.argv[1]
split = split_tasks(enumerate_tasks(seed=0), seed=0)
alltasks = split["learner"] + split["retriever"] + split["val"] + split["test"]
composites = split["learner"] + split["retriever"]
rows = make_queries(6000, alltasks, composites, 101, "learnerall", mode="named")
write_jsonl(out, rows)
print(len(alltasks), "tasks;", len(rows), "queries ->", out)
