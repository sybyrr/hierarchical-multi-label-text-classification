"""Run one classifier experiment end to end from its config file (Stage A = training on labels, Stage B = self-training).

    python scripts/run.py configs/<RUN_NAME>.json [--smoke] [--trace-updates N] [--device cpu]
                                            [--max-gpu-gb 14]

configs/<RUN_NAME>.json holds only the settings that differ from the baseline in src/config.py; the file name is
the RUN_NAME. A real run needs docs/experiments/<RUN_NAME>.md first (purpose, change and criteria written before
the result is known) and an empty outputs/new/<RUN_NAME>/. It writes there:
  run.json            settings, git state, the Eq. 7 target counts, loss per epoch, checks, label-free diagnostics
                      of both answer sheets, timings; rewritten after every stage
  train.log           everything printed
  plan_at_start.md    the experiments file as it was when the run started
  trace.json          Stage A: batches against applied optimizer updates, the scaler, and at the start of training
                      and the end of every epoch the loss parts, the gradient norm and the live GCN coordinates
                      (src/trace.py)
  model.pt, probs_test.pt        (git-ignored; under a path loss also logits_test.pt, the class logits before
                                 they are turned into path probabilities)
  submission.csv                 the answer rule without the neighbour rule (src/submission.py select_labels)
  submission_greedy.csv          the greedy path over the same probabilities (src/search.py greedy_path)
and copies the two answer sheets to submission/<RUN_NAME>.csv and submission/<RUN_NAME>_greedy.csv.
Before training, the Eq. 7 counts of the loaded targets must equal `expect_targets` of the config (a mismatch
stops the run); `expect_targets` may also hold `paths_sha256`, `labels_sha256`, `mask_sha256` and `soft_sha256`,
which tie every document to its own path, labels, mask and soft target (the counts alone do not). With `leaf_docs`
the mask is the one with the leaves of the non-teaching documents out, and `docs_teaching_their_leaf` and
`positive_in_the_loss` are counted as well.
--trace-updates N: Stage A only until N optimizer updates were applied, into outputs/new/_smoke/trace_<RUN_NAME>/;
it keeps train.log, run.json and trace.json, no model and no answer sheet. A config with `st_init` = <Stage A RUN_NAME> runs self-training instead (Stage B): it loads that
run's model.pt, trains on the whole train corpus without labels and records in run.json, at every recomputation
of Q, label-free numbers on how the predictions moved (`self_train.refresh`). --smoke: 1 epoch on 256 documents, 256 test documents, into outputs/new/_smoke/<RUN_NAME>/;
its answer sheets are not valid for Kaggle. --max-gpu-gb caps this process's GPU memory: above the card's own
memory Windows moves tensors to shared memory and a step gets several times slower without any error, so the cap
turns that into an out-of-memory error (a batch of 64 documents of 500 tokens peaks at 12.7 GiB).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

SMOKE_DOCS = 256


class Tee:
    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, s: str) -> None:
        for st in self.streams:
            st.write(s)

    def flush(self) -> None:
        for st in self.streams:
            st.flush()

    def isatty(self) -> bool:
        return False            # libraries then skip colour codes, keeping train.log plain


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8").stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", type=Path)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--trace-updates", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-gpu-gb", type=float, default=14.0)
    args = ap.parse_args()

    import torch
    import transformers

    from diag_submission import summarize
    from src.config import load_config, snapshot
    from src.data import Taxonomy, load_corpus
    from src.model import CachedDocs, CosineClassifier, TaxoClassifier
    from src.retrieval import terminal_paths
    from src.search import greedy_path
    from src.submission import select_labels, write_submission
    from src.trace import Trace
    from src.train import (doc_vectors, fit, fit_scale, logits, path_index, path_marginals, path_matrix, predict,
                           repeat_rare, seed_everything, self_train, target_logits, targets, tokenize, without_leaves)

    cfg = load_config(args.config)
    if cfg.loss not in ("bce", "path_ce", "path_soft_ce", "path_bce") or (cfg.loss != "bce" and (
            cfg.logit_offset != "none" or cfg.repeat_rare_leaf or cfg.st_init
            or (cfg.soft_targets and cfg.loss != "path_bce"))) or bool(cfg.path_targets) != (cfg.loss == "path_soft_ce"):
        sys.exit("loss is bce, path_ce, path_soft_ce or path_bce; a path loss takes no logit_offset, repeat_rare_leaf or "
                 "st_init, soft_targets only under path_bce, and path_targets belongs to path_soft_ce")
    if cfg.match == "cosine":
        if not cfg.class_init or cfg.loss != "bce" or cfg.logit_offset != "none" or cfg.st_init or cfg.doc_extra != "none" or cfg.doc_pool != "cls":
            sys.exit("match cosine needs class_init and takes loss bce, no logit_offset, st_init, doc_extra or doc_pool")
    elif cfg.match != "bilinear" or cfg.class_init or cfg.freeze_encoder:
        sys.exit("match is bilinear or cosine; class_init and freeze_encoder belong to cosine")
    if not 0 <= cfg.mask_inputs < 1 or (cfg.mask_inputs and (cfg.doc_pool != "cls" or cfg.freeze_encoder or cfg.st_init)):
        sys.exit("mask_inputs is a share of the word pieces of Stage A; not with doc_pool class_tokens (it does not read [MASK]) or freeze_encoder")
    run_name = args.config.stem
    plan = ROOT / "docs" / "experiments" / f"{run_name}.md"
    aside = args.smoke or bool(args.trace_updates)      # neither is a run of record
    run_dir = (ROOT / "outputs" / "new" / ("_smoke" if aside else "")
               / (f"trace_{run_name}" if args.trace_updates else run_name))
    if not aside:
        if not plan.exists():
            sys.exit(f"write docs/experiments/{run_name}.md first: purpose, change, criteria")
        if run_dir.exists() and any(run_dir.iterdir()):
            sys.exit(f"{run_dir} already has files; use a new config file name for a new run")
    run_dir.mkdir(parents=True, exist_ok=True)
    if not aside:
        shutil.copyfile(plan, run_dir / "plan_at_start.md")
    log_file = (run_dir / "train.log").open("w", encoding="utf-8", buffering=1)
    sys.stdout = Tee(sys.__stdout__, log_file)

    device = torch.device(args.device)
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.max_gpu_gb / total))
    record: dict = {
        "run_name": run_name, "status": "running", "smoke": args.smoke, "trace_updates": args.trace_updates, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git": {"commit": git("rev-parse", "HEAD"),
                "uncommitted": git("status", "--porcelain", "--", "src", "scripts", "configs").splitlines()},
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                     "transformers": transformers.__version__},
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "overrides": json.loads(args.config.read_text(encoding="utf-8")), "config": snapshot(cfg),
    }

    def save() -> None:
        (run_dir / "run.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    def digest(t: torch.Tensor) -> str:
        return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()

    save()
    print(f"run={run_name} overrides={record['overrides']} commit={record['git']['commit'][:7]} device={record['device']}")
    start = time.time()
    try:
        seed_everything(cfg.seed)
        tax = Taxonomy.load()
        train, test = load_corpus("train"), load_corpus("test")
        if args.smoke:
            train, test = train[:SMOKE_DOCS], test[:SMOKE_DOCS]
            cfg = replace(cfg, epochs=1)
        model = (CosineClassifier if cfg.match == "cosine" else TaxoClassifier)(tax, cfg).to(device)
        test_tokens = None

        def texts(docs: list[dict]) -> list[str]:
            return [cfg.doc_prefix + d["text"] for d in docs]

        t = time.time()
        if cfg.st_init:
            init = run_dir.parent / cfg.st_init / "model.pt"
            model.load_state_dict(torch.load(init, map_location=device))
            tokens = tokenize(model, texts(train), cfg.max_len_doc)
            depth = torch.tensor([tax.depth_min[c] for c in sorted(tax.id2raw)])
            roots = torch.tensor(tax.get_roots())
            first: dict = {}
            record["self_train"] = {"init": init.relative_to(ROOT).as_posix(), "docs": len(tokens), "refresh": []}

            def on_refresh(update: int, z: torch.Tensor, q: torch.Tensor) -> None:
                """Label-free numbers on the train predictions P and on the target Q, at each recomputation of Q."""
                # Q is ranked before the sigmoid: fp32 q is exactly 1 for several classes of a document
                top_p = torch.topk(z, 3, dim=1).indices
                top_q = torch.argsort(target_logits(z), dim=1, descending=True, stable=True)[:, :3]
                top_q32 = torch.topk(q, 3, dim=1).indices
                if not first:
                    first["top"] = top_p
                    sample = torch.randperm(len(tokens), generator=torch.Generator().manual_seed(0))[:64].tolist()
                    again = logits(model, cfg, [tokens[i] for i in sample])   # other batches: rows must still match
                    first["row_check"] = (torch.sigmoid(again) - torch.sigmoid(z[sample])).abs().mean().item()

                def same(a: torch.Tensor, b: torch.Tensor) -> float:
                    return (a.sort(dim=1).values == b.sort(dim=1).values).all(dim=1).float().mean().item()

                def shape(top: torch.Tensor) -> dict:
                    return {"depth_share": {str(d): round((depth[top] == d).float().mean().item(), 4)
                                            for d in sorted(set(depth.tolist()))},
                            "rows_with_root": round(torch.isin(top, roots).any(dim=1).float().mean().item(), 4)}

                p = torch.sigmoid(z)
                record["self_train"]["refresh"].append({
                    "update": update, "q_finite": bool(torch.isfinite(q).all()),
                    "class_mean_p": [round(v, 5) for v in p.mean(dim=0).quantile(torch.tensor([0.0, 0.5, 1.0])).tolist()],
                    "class_mean_q": [round(v, 5) for v in q.mean(dim=0).quantile(torch.tensor([0.0, 0.5, 1.0])).tolist()],
                    "top1_p_mean": round(p.max(dim=1).values.mean().item(), 4),
                    "top3_q_same_as_top3_p": round(same(top_p, top_q), 4),
                    "docs_where_fp32_q_top3_differs": int(round((1 - same(top_q32, top_q)) * len(tokens))),
                    "top3_p_same_as_at_start": round(same(top_p, first["top"]), 4),
                    "top3_p": shape(top_p), "top3_q": shape(top_q),
                    "row_check_mean_abs_diff": round(first["row_check"], 6),
                })
                print(f"[ST] Q at update {update}: {record['self_train']['refresh'][-1]}")
                save()

            kl = self_train(model, cfg, tokens, on_refresh=on_refresh)
            record["self_train"].update({"kl_per_epoch": [round(x, 4) for x in kl],
                                         "minutes": round((time.time() - t) / 60, 1)})
        else:
            with (ROOT / cfg.core).open(encoding="utf-8") as f:
                rows = list(map(json.loads, f))
            cores = {d["id"]: d["core"] for d in rows}
            if len(cores) != len(rows):
                raise ValueError(f"{cfg.core} repeats {len(rows) - len(cores)} document ids")
            if not {d["id"] for d in train} <= cores.keys():
                raise ValueError(f"{cfg.core} does not cover the train corpus")
            docs = [d for d in train if cores[d["id"]]]
            if cfg.extra_docs:
                with (ROOT / cfg.extra_docs).open(encoding="utf-8") as f:
                    more = list(map(json.loads, f))
                if {d["id"] for d in more} & cores.keys() or len({d["id"] for d in more}) != len(more):
                    raise ValueError(f"{cfg.extra_docs}: an id is repeated or is a train id")
                docs = docs + [{"id": d["id"], "text": d["text"]} for d in more]
                cores.update({d["id"]: d["core"] for d in more})
            y, mask = targets(tax, (cores[d["id"]] for d in docs), cfg.ancestors, cfg.exclude_children,
                              cfg.core_parents, cfg.seed)
            taught_leaves = {}
            if cfg.leaf_docs:
                blob = torch.load(ROOT / cfg.leaf_docs)
                if blob["ids"] != [d["id"] for d in docs]:
                    raise ValueError(f"{cfg.leaf_docs} is not in the order of the training documents")
                mask = without_leaves(mask, tax, blob["teach"])
                taught_leaves = {"docs_teaching_their_leaf": int(blob["teach"].sum()),
                                 "positive_in_the_loss": int((y * mask).sum().item())}
            lines = "".join(f"{d['id']}:{','.join(map(str, cores[d['id']]))}\n" for d in docs)
            record["targets"] = {"docs": len(docs), "docs_empty_core": len(train) - sum(bool(cores[d["id"]]) for d in train),
                                 "core_pairs": sum(len(cores[d["id"]]) for d in docs),
                                 "positive": int(y.sum().item()), "excluded": int((1 - mask).sum().item()),
                                 "paths_sha256": hashlib.sha256(lines.encode()).hexdigest(),
                                 "labels_sha256": digest(y), "mask_sha256": digest(mask), **taught_leaves}
            if cfg.logit_offset == "prior":
                positives = (y * mask).sum().item()
                negatives = mask.sum().item() - positives
                model.logit_offset.fill_(math.log(positives / negatives))
                record["logit_offset"] = {"value": model.logit_offset.item(), "positives": int(positives),
                                          "negatives": int(negatives)}
            if cfg.soft_targets:
                blob = torch.load(ROOT / cfg.soft_targets)
                soft = blob["target"].float()
                if blob["ids"] != [d["id"] for d in docs] or soft.shape != y.shape:
                    raise ValueError(f"{cfg.soft_targets} is not in the order of the training documents")
                other_side = 0 if cfg.soft_targets_free else int((((soft >= 0.5) != (y == 1)) & (mask > 0)).sum())
                if other_side or not torch.isfinite(soft).all() or soft.min() < 0 or soft.max() > 1:
                    raise ValueError(f"{cfg.soft_targets}: {other_side} pairs on the other side of 0.5, "
                                     f"range {soft.min().item()} .. {soft.max().item()}")
                record["targets"]["soft_sha256"] = digest(soft)
                record["soft_targets"] = {"sum_in_the_loss": round((soft * mask).sum().item(), 3),
                                          "sum_left_out": round((soft * (1 - mask)).sum().item(), 3),
                                          "negatives_at_least_0.1": int(((soft >= 0.1) & (y == 0) & (mask > 0)).sum())}
                y = soft
            ce = None
            if cfg.loss != "bce":
                terminal = terminal_paths(tax)
                taught = path_index((cores[d["id"]] for d in docs), terminal)
                by_length = Counter(len(terminal[j]) for j in taught.tolist())
                record["targets"]["taught_paths_by_length"] = {str(k): by_length[k] for k in sorted(by_length)}
                ce = (path_matrix(terminal, y.shape[1]), taught)
                if cfg.loss == "path_bce":
                    ce = (ce[0], None)
                elif cfg.loss == "path_soft_ce":
                    blob = torch.load(ROOT / cfg.path_targets)
                    spread = blob["target"].float()
                    if blob["ids"] != [d["id"] for d in docs] or spread.shape != (len(docs), len(terminal)):
                        raise ValueError(f"{cfg.path_targets} is not in the order of the training documents")
                    if (not torch.equal(spread.argmax(dim=1), taught) or spread.min() < 0
                            or (spread.double().sum(dim=1) - 1).abs().max() > 1e-4):
                        raise ValueError(f"{cfg.path_targets}: not a distribution over the paths whose best path is the taught one")
                    record["targets"]["path_targets_sha256"] = digest(spread)
                    ce = (ce[0], spread)
            print(f"targets: {record['targets']}")
            wrong = {k: (record["targets"].get(k), v) for k, v in cfg.expect_targets.items()
                     if record["targets"].get(k) != v}
            if wrong and not args.smoke:
                raise ValueError(f"Eq. 7 counts differ from expect_targets (got, expected): {wrong}")
            save()
            tokens = tokenize(model, texts(docs), cfg.max_len_doc)
            if cfg.match == "cosine":
                begin = torch.load(ROOT / cfg.class_init)
                begin = (begin["vecs"] if isinstance(begin, dict) else begin).float()
                if begin.shape != model.class_table.shape or not torch.isfinite(begin).all():
                    raise ValueError(f"{cfg.class_init}: {tuple(begin.shape)} is not one finite vector per class")
                model.class_table.data.copy_(begin)
                if cfg.freeze_encoder:      # the document vectors once, then the encoder is put aside
                    test_tokens = tokenize(model, texts(test), cfg.max_len_doc)
                    vecs = doc_vectors(model, cfg, tokens + test_tokens)
                    model.bert = CachedDocs(vecs).to(device)
                    tokens = [[i] for i in range(len(docs))]
                    test_tokens = [[len(docs) + j] for j in range(len(test))]
                cos = logits(model, cfg, tokens)            # alpha is 1 and beta 0 here: the cosines themselves
                alpha, beta, fitted = fit_scale(cos, y, mask)
                model.alpha.data.fill_(alpha)
                model.beta.data.fill_(beta)
                record["cosine_head"] = {"class_init_sha256": digest(begin), "minutes_before_training": round((time.time() - t) / 60, 1),
                                         **fitted}
                print(f"cosine head: {record['cosine_head']}")
                save()
            if cfg.repeat_rare_leaf:
                idx = repeat_rare([cores[d["id"]] for d in docs], cfg.repeat_rare_leaf)
                tokens, y, mask = [tokens[i] for i in idx], y[idx], mask[idx]
                record["targets"]["docs_per_epoch"] = len(idx)
                print(f"repeat_rare_leaf {cfg.repeat_rare_leaf}: {len(idx)} documents per epoch")
                save()

            def keep(update: int) -> None:
                if update == cfg.checkpoint_at_update:
                    torch.save(model.state_dict(), run_dir / f"model_at_{update}.pt")
                    print(f"kept model_at_{update}.pt")

            first = torch.randperm(len(tokens), generator=torch.Generator().manual_seed(cfg.seed))[:cfg.batch_size]
            trace = Trace(model)
            losses = fit(model, cfg, tokens, y, mask, on_update=keep if cfg.checkpoint_at_update else None,
                         trace=trace, stop_after_updates=args.trace_updates, paths=ce)
            record["stage_a"] = {"loss_per_epoch": [round(x, 4) for x in losses],
                                 "minutes": round((time.time() - t) / 60, 1),
                                 "batches": trace.batches, "updates": trace.updates,
                                 "skipped_batches": trace.skipped,
                                 "first_batch_ids": [] if cfg.repeat_rare_leaf else [docs[i]["id"] for i in first.tolist()]}
            (run_dir / "trace.json").write_text(json.dumps(trace.record(), ensure_ascii=False) + "\n", encoding="utf-8")
            if args.trace_updates:
                record["status"] = "trace only"
                return
        torch.save(model.state_dict(), run_dir / "model.pt")
        save()

        t = time.time()
        if cfg.loss != "bce":
            terminal = terminal_paths(tax)
            member = path_matrix(terminal, len(tax.id2raw))
            z = logits(model, cfg, tokenize(model, texts(test), cfg.max_len_doc))
            torch.save(z, run_dir / "logits_test.pt")
            probs = path_marginals(z, member)
            q = torch.softmax(z.float() @ member.T, dim=1)
            length = member.sum(dim=1)
            best = Counter(int(length[j]) for j in q.argmax(dim=1).tolist())
            record["paths"] = {"probability_by_path_length": {str(int(k)): round(q[:, length == k].sum(dim=1).mean().item(), 6)
                                                              for k in length.unique().tolist()},
                               "best_path_by_length": {str(k): best[k] for k in sorted(best)},
                               "class_probability_sum_mean": round(probs.sum(dim=1).mean().item(), 4),
                               "expected_path_length_mean": round((q @ length).mean().item(), 4)}
        else:
            probs = predict(model, cfg, test_tokens or tokenize(model, texts(test), cfg.max_len_doc))
        torch.save(probs, run_dir / "probs_test.pt")
        ids = [d["id"] for d in test]
        sheets = {"submission": select_labels(probs, cfg.pred_top_k, cfg.pred_min_labels, cfg.pred_threshold),
                  "submission_greedy": [greedy_path(tax, lambda _, r=row.tolist(): r) for row in probs]}
        top3 = torch.topk(probs, k=3, dim=1).values
        record["predict"] = {
            "minutes": round((time.time() - t) / 60, 1), "shape": list(probs.shape),
            "finite": bool(torch.isfinite(probs).all()), "top1_prob_mean": round(top3[:, 0].mean().item(), 4),
            "top3_prob_mean": round(top3[:, 2].mean().item(), 4),
            "distinct_answers": {k: len({tuple(sorted(v)) for v in rows}) for k, rows in sheets.items()},
        }
        for name, rows in sheets.items():
            write_submission(run_dir / f"{name}.csv", ids, rows)
            record[name] = summarize(rows, tax)
        checks = {"probs_shape": list(probs.shape) == [len(test), len(tax.id2raw)],
                  "probs_finite": record["predict"]["finite"],
                  "not_constant": all(n > 1 for n in record["predict"]["distinct_answers"].values())}
        record["checks"] = checks
        if not args.smoke:
            if not all(checks.values()):
                raise ValueError(f"output checks failed, no copy made in submission/: {checks}")
            for name in sheets:
                copy = ROOT / "submission" / f"{run_name}{name.removeprefix('submission')}.csv"
                shutil.copyfile(run_dir / f"{name}.csv", copy)
        record["status"] = "done" if all(checks.values()) else "failed checks"
    except BaseException as e:
        record["status"] = f"error: {type(e).__name__}: {e}"
        raise
    finally:
        record["minutes"] = round((time.time() - start) / 60, 1)
        if device.type == "cuda":
            record["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        save()
        print(f"status={record['status']} minutes={record['minutes']}")


if __name__ == "__main__":
    main()
