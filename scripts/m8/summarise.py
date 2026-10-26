"""The tables of docs/m8.md from the outputs of the M8 runs in results/m8.

The cluster jobs of scripts/m8 write, per run, the printout of the subcommand
(<label>.txt), the report of GNU time -v (<label>.time), the cost sheet per site
(<label>.cost.csv or <label>-cost.csv) and, for phase A, one row per chunk (<label>.csv).
The laptop runs of the code items of M8 are in results/m8/laptop, with the report of
/usr/bin/time -l. This script reads all of them and writes

- results/m8/runs.csv: one row per run, its sizes, times, proof and memory;
- results/m8/chunks.csv: one row per chunk of phase A;
- results/m8/kinds.csv and results/m8/categories.csv: the cost sheet of each run
  summed per node type and per category, in the columns of results/p2_cost.csv, which
  the fit of the constants reads;

and prints the tables of the note in Markdown. With --pack, the outputs are moved
into results/m8/raw.tar.xz (the printouts, the reports of time and the rows per
chunk) and results/m8/cost.tar.xz (the cost sheets per site, 45 MB unpacked), which
the script reads from then on.

Usage: python3 scripts/m8/summarise.py [--pack]
"""

from __future__ import annotations

import csv
import io
import re
import statistics
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "results" / "m8"

# Threads of each job, by directory; the thread sweeps name theirs (-t<n>-).
THREADS = {
    "m8-queries-23489883": 64,
    "m8-queries16-23496702": 16,
    "m8-chunks-23489888": 64,
    "m8-chunks-23489889": 64,
    "m8-chunks-23489890": 64,
    "m8-chunks32-23496703": 32,
    "m8-chunks32-23496704": 32,
    "m8-offline-23489884": 64,
    "m8-offline-23489885": 192,
    "23489886": 16,
    "23489887": 16,
    "m8-build-23489882": 32,
    "laptop": 8,
}
FEATURES = {"cmc": 9, "PhishingWebsites": 30, "pendigits": 16, "phoneme": 5, "small": 19}
COST_COLUMNS = [
    "mults_wa",
    "mults_aa",
    "matmul_sumcheck",
    "mults_elementwise",
    "lookups",
    "range_checks",
    "range_limbs",
    "sumcheck_terms",
    "restricted_entries",
    "committed_entries",
    "seconds",
]

NUM = r"([0-9.]+)"


def search(pattern: str, text: str, cast=float, default=None):
    m = re.search(pattern, text, re.M)
    return cast(m.group(1)) if m else default


def seconds_of(clock: str) -> float:
    parts = [float(p) for p in clock.split(":")]
    out = 0.0
    for p in parts:
        out = 60 * out + p
    return out


def parse_time(text: str | None) -> dict:
    """GNU time -v on the cluster, /usr/bin/time -l on the laptop (appended to the .txt)."""
    if not text:
        return {}
    out = {}
    if "Maximum resident set size (kbytes)" in text:
        out["rss_gb"] = search(r"Maximum resident set size \(kbytes\): (\d+)", text) / 2**20
        out["wall_s"] = seconds_of(search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (\S+)", text, str))
        out["user_s"] = search(r"User time \(seconds\): " + NUM, text)
        out["sys_s"] = search(r"System time \(seconds\): " + NUM, text)
    elif "maximum resident set size" in text:
        out["rss_gb"] = search(r"(\d+)\s+maximum resident set size", text) / 2**30
        out["wall_s"] = search(NUM + r" real", text)
        out["user_s"] = search(NUM + r" user", text)
        out["sys_s"] = search(NUM + r" sys", text)
    return out


def tree() -> dict[str, str]:
    """Every output by its path under results/m8: the files on disk, then the archives."""
    files: dict[str, str] = {}
    for name in ("raw.tar.xz", "cost.tar.xz"):
        packed = ROOT / name
        if packed.exists():
            with tarfile.open(packed) as tar:
                for member in tar.getmembers():
                    f = tar.extractfile(member)
                    if f:
                        files[member.name] = f.read().decode(errors="replace")
    for p in ROOT.rglob("*"):
        if p.is_file() and p.parent != ROOT:
            files[str(p.relative_to(ROOT))] = p.read_text(errors="replace")
    return files


def threads_of(job: str, stem: str) -> int:
    """The threads of a run: by job, and in a job of scripts/m8/batch.sbatch
    (m8-batch-<id>) 32 for a chunk and 16 for a query."""
    if job.startswith("m8-batch-"):
        return 32 if stem.startswith("block3") else 16
    return THREADS.get(job, 0)


def label_fields(job: str, stem: str) -> dict:
    """What the file name says: the part of the job, the run, the setting and the repeat."""
    out = {"job": job, "label": stem, "threads": threads_of(job, stem)}
    m = re.match(r"(grid|block3|setting|threads|full|batch|laptop)-(\S+?_s\d+_N\d+|small_segment_N40)-(\S+?)(?:-(\d+))?$", stem)
    if m:
        part, run, rest, rep = m.groups()
        out.update(part=part, run=run, rep=int(rep) if rep else 1)
        if part == "threads":
            out["threads"] = int(rest.lstrip("t"))
            out["setting"] = "default"
            out["pcs"] = "whir"
        elif part in ("grid", "block3"):
            out["pcs"], out["setting"] = rest, "default"
        elif part == "full":
            out["pcs"], out["setting"], out["cut"] = "whir", "default", rest
        else:
            out["pcs"], out["setting"] = "whir", rest
    elif stem.startswith("task-"):
        out.update(part="column", rep=1, pcs="whir", setting="default", cut="column", task=int(stem[5:]))
    elif stem.startswith("smoke-"):
        out.update(part="smoke", rep=1)
    return out


def parse_txt(text: str) -> tuple[dict, list[dict], dict[str, list[dict]]]:
    row: dict = {}
    m = re.search(r"^query under (\w+): (\S+) (?:row \d+|rows (\d+) to (\d+) in one proof), N = (\d+), G = (\d+), C = (\d+), (\d+) attention pairs", text, re.M)
    if m:
        pcs, run, lo, hi, n, g, c, pairs = m.groups()
        row.update(kind="query", pcs=pcs, run=run, N=int(n), G=int(g), C=int(c), pairs=int(pairs))
        row["batch"] = int(hi) - int(lo) + 1 if lo else 1
        row["prover_s"] = search(r"prover " + NUM + r" s, verifier", text)
        row["verifier_s"] = search(r"verifier " + NUM + r" s$", text)
        row["committed"] = search(r"(\d+) committed entries", text, int)
        row["proof_b"] = search(r"^proof: .*total (\d+) B", text, int)
        row["messages_b"] = search(r"^proof: .*messages (\d+) B", text, int)
        row["openings_b"] = search(r"^proof: .*openings (\d+) B", text, int)
        row["com_w_s"] = search(r"com_W " + NUM + r" s and com_KV", text)
        row["com_kv_s"] = search(r"com_KV " + NUM + r" s once", text)
        for k in (1, 16):
            row[f"cache{k}_open_s"] = search(rf"cache opening at {k} points: open " + NUM, text)
            row[f"cache{k}_b"] = search(rf"cache opening at {k} points: .*s, (\d+) B", text, int)
    m = re.search(r"^phase A under (\w+): (\S+), N = (\d+), G = (\d+), C = (\d+), cut by (\w+), (\d+) chunks", text, re.M)
    if m:
        pcs, run, n, g, c, cut, chunks = m.groups()
        row.update(kind="phaseA", pcs=pcs, run=run, N=int(n), G=int(g), C=int(c), cut=cut, chunks_of_cut=int(chunks))
        m = re.search(r"^total: prover " + NUM + r" s, verifier " + NUM + r" s, (\d+) pairs, proofs (\d+) B", text, re.M)
        if m:
            row["prover_s"], row["verifier_s"] = float(m.group(1)), float(m.group(2))
            row["pairs"], row["proof_b"] = int(m.group(3)), int(m.group(4))
        row["verified"] = "every chunk verified" in text
        row["pass_s"] = search(r"the pass of phase A " + NUM + r" s", text)
    row["commit_s"] = search(r"^commitment: commit " + NUM, text)
    row["open_s"] = search(r"^commitment: .*open " + NUM, text)
    row["peak_mb"] = search(r"^peak RSS (\d+) MB", text, int)
    chunks = []
    for m in re.finditer(
        r"^(\S+(?: \d+){0,2}?)\s+(\d+) nodes\s+(\d+) constraints\s+(\d+) sites in\s+(\d+) instances\s+(\d+) pairs\s+(\d+) committed\s+advice "
        + NUM + r" s\s+limbs " + NUM + r" s\s+prover " + NUM + r" s\s+verifier " + NUM + r" s\s+proof (\d+) B",
        text,
        re.M,
    ):
        name, nodes, cons, sites, inst, pairs, com, adv, limbs, prov, ver, proof = m.groups()
        chunks.append(
            dict(chunk=name.strip(), nodes=int(nodes), constraints=int(cons), sites=int(sites), instances=int(inst), pairs=int(pairs),
                 committed=int(com), advice_s=float(adv), limbs_s=float(limbs), prover_s=float(prov), verifier_s=float(ver), proof_b=int(proof))
        )
    tables: dict[str, list[dict]] = {}
    for title in ("node type", "category"):
        block = re.search(rf"^prover, {title}.*\n((?:.+\n)+)", text, re.M)
        if not block:
            continue
        rows = []
        for line in block.group(1).splitlines():
            parts = line.rsplit(None, 8)
            if len(parts) != 9 or not parts[-1].endswith("%"):
                continue
            rows.append(dict(name=parts[0].strip(), seconds=float(parts[1]), terms=int(parts[2]), restricted=int(parts[3]),
                             committed=int(parts[4]), lookups=int(parts[5]), range_limbs=int(parts[6]), elementwise=int(parts[7])))
        tables[title] = rows
    return row, chunks, tables


def sum_cost(rows: list[dict], key: str) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = defaultdict(lambda: dict.fromkeys(COST_COLUMNS, 0.0))
    for r in rows:
        acc = out[r[key]]
        for c in COST_COLUMNS:
            acc[c] += float(r[c])
    return out


def load() -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    files = tree()
    runs, chunks, kinds, categories = [], [], [], []
    for path in sorted(p for p in files if p.endswith(".txt")):
        stem = path[: -len(".txt")]
        job = Path(path).parent.name
        meta = label_fields(job, Path(stem).name)
        if meta.get("part") == "smoke":
            continue
        row, cs, _ = parse_txt(files[path])
        if not row:
            continue
        row = {**meta, **row}
        dataset = row["run"].split("_s")[0]
        row["dataset"] = dataset
        row["F"] = FEATURES.get(dataset, "")
        row.update(parse_time(files.get(stem + ".time")) or parse_time(files[path]))
        runs.append(row)
        label = Path(stem).name
        for c in cs:
            chunks.append({"job": job, "label": label, "run": row["run"], "cut": row.get("cut", "block"), "threads": row["threads"], **c})
        costs = next((list(csv.DictReader(io.StringIO(files[stem + s]))) for s in (".cost.csv", "-cost.csv") if stem + s in files), [])
        for key, sink in (("kind", kinds), ("category", categories)):
            for name, acc in sorted(sum_cost(costs, key).items()):
                sink.append({"job": job, "label": label, key: name, **acc})
    return runs, chunks, kinds, categories


def write(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def pack() -> None:
    """Move the outputs into raw.tar.xz and the cost sheets per site into cost.tar.xz."""
    paths = sorted(p for p in ROOT.rglob("*") if p.is_file() and p.parent != ROOT)
    cost_sheets = [p for p in paths if p.name.endswith(("cost.csv", "-cost.csv"))]
    raw = [p for p in paths if p not in cost_sheets]
    for name, members in (("cost.tar.xz", cost_sheets), ("raw.tar.xz", raw)):
        if not members:
            continue
        target = ROOT / name
        before = tree() if target.exists() else {}
        with tarfile.open(target, "w:xz", preset=9) as tar:
            for rel, text in sorted(before.items()):
                if rel.endswith(("cost.csv", "-cost.csv")) == (name == "cost.tar.xz") and not (ROOT / rel).exists():
                    data = text.encode()
                    info = tarfile.TarInfo(rel)
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
            for p in members:
                tar.add(p, arcname=str(p.relative_to(ROOT)))
    for p in paths:
        p.unlink()
    for d in sorted((p for p in ROOT.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
        if not any(d.iterdir()):
            d.rmdir()


# --------------------------------------------------------------------------- tables


def rng(values: list[float], fmt: str = "{:.1f}") -> str:
    values = [v for v in values if v is not None]
    if not values:
        return ""
    lo, hi = min(values), max(values)
    return fmt.format(lo) if fmt.format(lo) == fmt.format(hi) else f"{fmt.format(lo)} to {fmt.format(hi)}"


def mb(b) -> str:
    return f"{b / 1e6:.2f}" if b is not None else ""


def group(runs: list[dict], **want) -> dict[tuple, list[dict]]:
    out: dict[tuple, list[dict]] = defaultdict(list)
    for r in runs:
        if all(r.get(k) == v for k, v in want.items()):
            out[(r["dataset"], r["N"], r.get("pcs"), r.get("setting"), r.get("threads"))].append(r)
    return out


def order(key: tuple) -> tuple:
    return (key[0] != "cmc", key[0], key[1], key[2] != "whir", str(key[3]), key[4] or 0)


def print_table(title: str, header: list[str], rows: list[list[str]]) -> None:
    print(f"\n**{title}**\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(r) + " |")


def tables(runs: list[dict], chunks: list[dict], kinds: list[dict]) -> None:
    # Queries under both commitments, 16 threads.
    rows = []
    for key, rs in sorted(group(runs, job="m8-queries16-23496702", part="grid").items(), key=lambda kv: order(kv[0])):
        d, n, pcs, _, _ = key
        share = [100 * (r["commit_s"] + r["open_s"]) / r["prover_s"] for r in rs]
        rows.append([f"{d}, N = {n}", pcs, rng([r["prover_s"] for r in rs], "{:.2f}"), rng(share, "{:.0f}%"),
                     rng([r["verifier_s"] for r in rs], "{:.2f}"), mb(rs[0]["proof_b"]), mb(rs[0]["messages_b"]),
                     rng([r["rss_gb"] for r in rs], "{:.1f}")])
    print_table("Queries, 16 threads, three runs each", ["Run", "PCS", "Prover (s)", "Commitment share", "Verifier (s)", "Proof (MB)", "Messages (MB)", "Peak (GB)"], rows)

    rows = []
    for key, rs in sorted(group(runs, job="m8-queries16-23496702", part="grid", pcs="whir").items(), key=lambda kv: order(kv[0])):
        d, n = key[0], key[1]
        rows.append([f"{d}, N = {n}", rng([r["com_kv_s"] for r in rs], "{:.2f}"), rng([r["cache1_open_s"] for r in rs], "{:.2f}"),
                     rng([r["cache16_open_s"] for r in rs], "{:.2f}"), f"{rs[0]['cache1_b'] / 1e3:.0f}", f"{rs[0]['cache16_b'] / 1e3:.0f}"])
    print_table("com_KV under WHIR, made once and opened at 1 and 16 points, 16 threads", ["Run", "Commit (s)", "Open 1 (s)", "Open 16 (s)", "1 (KB)", "16 (KB)"], rows)

    rows = []
    for key, rs in sorted(group(runs, job="m8-chunks32-23496703", part="block3").items(), key=lambda kv: order(kv[0])):
        d, n, pcs, _, _ = key
        share = [100 * (r["commit_s"] + r["open_s"]) / r["prover_s"] for r in rs]
        rows.append([f"{d}, N = {n}", pcs, rng([r["prover_s"] for r in rs], "{:.1f}"), rng(share, "{:.0f}%"),
                     rng([1e9 * r["prover_s"] / r["pairs"] for r in rs], "{:.0f}"), rng([r["verifier_s"] for r in rs], "{:.2f}"),
                     mb(rs[0]["proof_b"]), rng([r["rss_gb"] for r in rs], "{:.1f}")])
    print_table("Block 3 cut by blocks, 32 threads, three runs each", ["Run", "PCS", "Prover (s)", "Commitment share", "ns per pair", "Verifier (s)", "Proof (MB)", "Peak (GB)"], rows)

    rows = []
    for job in ("m8-chunks32-23496704", "m8-queries-23489883"):
        what = "block 3, 32 threads" if "chunks" in job else "query, 64 threads"
        base_job = "m8-chunks32-23496703" if "chunks" in job else "m8-queries-23489883"
        base_part = "block3" if "chunks" in job else "grid"
        for dataset in ("cmc", "PhishingWebsites"):
            base = [r for r in runs if r["job"] == base_job and r.get("part") == base_part and r["dataset"] == dataset and r["N"] == 1024 and r.get("pcs") == "whir"]
            sets = group([r for r in runs if r["job"] == job and r.get("part") == "setting" and r["dataset"] == dataset])
            entries = [("default", base)] + [(k[3], v) for k, v in sorted(sets.items(), key=lambda kv: str(kv[0][3]))]
            for setting, rs in entries:
                if not rs:
                    continue
                rows.append([what, f"{dataset}, N = 1024", setting, rng([r["prover_s"] for r in rs], "{:.1f}"), mb(rs[0]["proof_b"]),
                             f"{rs[0].get('committed') or sum(c['committed'] for c in chunks if c['label'] == rs[0]['label'] and c['job'] == rs[0]['job']):.3g}",
                             rng([r["rss_gb"] for r in rs], "{:.1f}")])
    print_table("Settings at N = 1024, three runs each", ["Proof", "Run", "Setting", "Prover (s)", "Proof (MB)", "Committed", "Peak (GB)"], rows)

    rows = []
    for job, part, what in (("m8-queries-23489883", "threads", "query, PhishingWebsites N = 1024"), ("m8-chunks-23489890", "threads", "block 3, cmc N = 512")):
        g = group([r for r in runs if r["job"] == job and r.get("part") == part])
        for key, rs in sorted(g.items(), key=lambda kv: kv[0][4]):
            rows.append([what, str(key[4]), rng([r["prover_s"] for r in rs], "{:.1f}"), f"{statistics.median(r['prover_s'] for r in rs):.1f}",
                         rng([r["user_s"] / r["wall_s"] for r in rs], "{:.1f}")])
    print_table("Thread sweeps, one node, three runs each", ["Proof", "Threads", "Prover (s)", "Median (s)", "CPU per wall second"], rows)

    rows = []
    for r in sorted((r for r in runs if r.get("part") == "full"), key=lambda r: (r["cut"], r["dataset"] != "cmc", r["N"])):
        rows.append([f"{r['dataset']}, N = {r['N']}", r["cut"], str(r["threads"]), f"{r['wall_s'] / 60:.1f}", f"{r['prover_s']:.0f}",
                     f"{r['verifier_s']:.1f}", mb(r["proof_b"]), f"{r['rss_gb']:.1f}", "yes" if r.get("verified") else "no"])
    for job in ("23489886", "23489887"):
        rs = [r for r in runs if r["job"] == job]
        if not rs:
            continue
        cs = [c for c in chunks if c["job"] == job]
        rows.append([f"{rs[0]['dataset']}, N = {rs[0]['N']}", f"column, {len(rs)} tasks", "16", f"{max(r['wall_s'] for r in rs) / 60:.1f} per task at most",
                     f"{sum(c['prover_s'] for c in cs):.0f}", f"{sum(c['verifier_s'] for c in cs):.1f}", mb(sum(c["proof_b"] for c in cs)),
                     f"{max(r['rss_gb'] for r in rs):.1f}", "yes" if all(r.get("verified") for r in rs) else "no"])
    print_table("The whole one-time phase, one run each", ["Run", "Cut", "Threads", "Wall (min)", "Prover (s)", "Verifier (s)", "Proof (MB)", "Peak (GB)", "Verified"], rows)

    rows = []
    sets = (("m8-queries16-23496702", "grid-PhishingWebsites_s0_N1024-whir"), ("m8-chunks32-23496703", "block3-PhishingWebsites_s0_N1024-whir"),
            ("m8-offline-23489884", "full-PhishingWebsites_s0_N1024-block"))
    medians = []
    for job, prefix in sets:
        labels = sorted({k["label"] for k in kinds if k["job"] == job and k["label"].startswith(prefix)})
        total = statistics.median(sum(float(k["seconds"]) for k in kinds if k["job"] == job and k["label"] == lab) for lab in labels)
        by: dict[str, list[float]] = defaultdict(list)
        for k in kinds:
            if k["job"] == job and k["label"] in labels:
                by[k["kind"]].append(float(k["seconds"]))
        medians.append(({n: statistics.median(v) for n, v in by.items()}, total))
    for name in sorted({n for m, _ in medians for n in m}, key=lambda n: -medians[1][0].get(n, 0)):
        rows.append([name] + [f"{m.get(name, 0):.2f} s, {100 * m.get(name, 0) / t:.1f}%" for m, t in medians])
    print_table("The prover per node type, the median of the runs, N = 1024, F = 30", ["Node type", "Query, 16 threads", "Block 3, 32 threads", "Phase A cut by blocks"], rows)

    # The M8 code on a node (scripts/m8/batch.sbatch), when its outputs are there.
    for job in sorted({r["job"] for r in runs if r["job"].startswith("m8-batch-")}):
        rows = []
        g: dict[tuple, list[dict]] = defaultdict(list)
        for r in runs:
            if r["job"] == job:
                g[(r["part"], r["dataset"], r["N"], r.get("setting"), r["threads"])].append(r)
        for (part, d, n, setting, threads), rs in sorted(g.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], str(kv[0][3]))):
            k = rs[0].get("batch") or 1
            rows.append([part, f"{d}, N = {n}", str(setting), str(threads), str(k), rng([r["prover_s"] / k for r in rs], "{:.2f}"),
                         rng([r["verifier_s"] / k for r in rs], "{:.3f}"), mb(rs[0]["proof_b"] / k), rng([r["rss_gb"] for r in rs], "{:.1f}")])
        print_table(f"The M8 code on a node, job {job}, per query", ["Part", "Run", "Setting", "Threads", "Rows per proof", "Prover (s)", "Verifier (s)", "Proof (MB)", "Peak (GB)"], rows)

    rows = []
    for r in sorted((r for r in runs if r["job"] == "laptop"), key=lambda r: r["label"]):
        rows.append([r["label"], f"{r['prover_s']:.2f}", f"{r['verifier_s']:.3f}", mb(r["proof_b"]), mb(r.get("messages_b")), mb(r.get("openings_b")), f"{r.get('rss_gb', 0):.1f}"])
    print_table("Laptop runs of the code items, 8 threads, one run each", ["Label", "Prover (s)", "Verifier (s)", "Proof (MB)", "Messages (MB)", "Openings (MB)", "Peak (GB)"], rows)


def main() -> None:
    if "--pack" in sys.argv:
        pack()
    runs, chunks, kinds, categories = load()
    write(ROOT / "runs.csv", runs)
    write(ROOT / "chunks.csv", chunks)
    write(ROOT / "kinds.csv", kinds)
    write(ROOT / "categories.csv", categories)
    tables(runs, chunks, kinds)


if __name__ == "__main__":
    main()
