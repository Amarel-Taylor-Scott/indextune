"""indextune command-line interface.

``indextune demo`` builds a synthetic labeled corpus, tunes a retrieval config
on held-out queries, and prints the winner, the leaderboard, and the controls
(default + random config) — self-checking that tuning beats a random config.

``indextune tune docs.txt --labels labels.txt`` tunes on your own corpus (one
document per line; one integer cluster/label per line).
"""

import argparse
import sys

from .tune import default_space, make_clustered_corpus, tune


def _print_result(res, n_docs, out):
    out.write("\nWinner: %s\n" % res.best.describe())
    b = res.best_test
    out.write("  held-out precision@k = %.3f   (train %.3f, overfit gap %+.3f)\n"
              % (b.precision, res.train_precision, res.overfit_gap))
    out.write("  cost = %.0f candidates / %d docs examined   (LSH fidelity %.2f, dim %d)\n"
              % (b.mean_candidates, n_docs, b.lsh_recall, b.dim))
    out.write("\n  Controls (held-out precision@k):\n")
    out.write("    default config : %.3f\n" % res.default_test.precision)
    out.write("    random config  : %.3f\n" % res.random_test.precision)
    out.write("\n  Leaderboard (top 5 by train precision):\n")
    for cfg, ev in res.leaderboard[:5]:
        out.write("    %.3f  cand=%4.0f dim=%3d  %s\n"
                  % (ev.precision, ev.mean_candidates, ev.dim, cfg.describe()))
    ok = res.tuning_helps
    out.write("\n  tuning beats random config: %s\n" % ("YES" if ok else "NO"))
    return 0 if ok else 1


def cmd_demo(args, out=sys.stdout):
    docs, labels = make_clustered_corpus(seed=args.seed)
    out.write("indextune demo — %d docs, %d clusters, tuning %d configs\n"
              % (len(docs), len(set(labels)), len(default_space())))
    res = tune(docs, labels, k=args.k, budget_candidates=args.budget, seed=args.seed)
    return _print_result(res, len(docs), out)


def cmd_tune(args, out=sys.stdout):
    with open(args.docs, encoding="utf-8") as f:
        docs = [ln.rstrip("\n") for ln in f if ln.strip()]
    with open(args.labels, encoding="utf-8") as f:
        labels = [int(ln.strip()) for ln in f if ln.strip()]
    if len(docs) != len(labels):
        out.write("error: %d docs but %d labels\n" % (len(docs), len(labels)))
        return 2
    out.write("indextune — %d docs, %d labels\n" % (len(docs), len(set(labels))))
    res = tune(docs, labels, k=args.k, budget_candidates=args.budget, seed=args.seed)
    return _print_result(res, len(docs), out)


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="indextune",
        description="Self-tune a retrieval index (embedder x dims x LSH) on held-out queries.")
    sub = p.add_subparsers(dest="cmd")
    d = sub.add_parser("demo", help="tune on a synthetic labeled corpus (self-check)")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--k", type=int, default=5)
    d.add_argument("--budget", type=float, default=0.4,
                   help="max mean candidates as a fraction of corpus size")
    t = sub.add_parser("tune", help="tune on your own labeled corpus")
    t.add_argument("docs")
    t.add_argument("--labels", required=True)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--k", type=int, default=5)
    t.add_argument("--budget", type=float, default=0.4)

    args = p.parse_args(argv)
    if args.cmd == "demo":
        return cmd_demo(args)
    if args.cmd == "tune":
        return cmd_tune(args)
    p.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
