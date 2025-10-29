import subprocess, math, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path

# Folder for results
workdir = Path("matmul_benchmark")
workdir.mkdir(exist_ok=True)

# Sizes to test
sizes = [128, 256, 512, 768, 1024, 2048]
runs_per_size = 3
results = []

# Paths to tools
native_path = workdir / "matmul_native.exe"
emcc_js = workdir / "matmul.js"  # emcc should generate this

def run_cmd(cmd, timeout=120):
    """Run a shell command and capture stdout/stderr"""
    try:
        proc = subprocess.run(
            cmd, shell=True, check=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, timeout=timeout
        )
        return proc.stdout.strip(), proc.stderr.strip()
    except Exception as e:
        return "", str(e)

def parse_line(line):
    """Parse 'N=... runs=... best=... mean=...' into dict"""
    try:
        d = {}
        for p in line.split():
            if "=" in p:
                k, v = p.split("=", 1)
                d[k] = v
        return d
    except:
        return {}

# --- Native binary ---
if not native_path.exists():
    run_cmd(f"gcc -O3 matmul.c -o {native_path}")

if native_path.exists():
    for N in sizes:
        out, err = run_cmd(f"{native_path} {N} {runs_per_size}", timeout=300)
        line = next((l for l in (out + "\n" + err).splitlines()
                     if "N=" in l and "mean=" in l), "")
        parsed = parse_line(line)
        if parsed:
            results.append({
                "impl": "native",
                "size": int(parsed.get("N", N)),
                "best": float(parsed.get("best", math.nan)),
                "mean": float(parsed.get("mean", math.nan))
            })

# --- WASM (Emscripten + Node.js) ---
if emcc_js.exists():
    for N in sizes:
        out, err = run_cmd(f"node {emcc_js} {N} {runs_per_size}", timeout=300)
        line = next((l for l in (out + "\n" + err).splitlines()
                     if "N=" in l and "mean=" in l), "")
        parsed = parse_line(line)
        if parsed:
            results.append({
                "impl": "wasm_emcc+node",
                "size": int(parsed.get("N", N)),
                "best": float(parsed.get("best", math.nan)),
                "mean": float(parsed.get("mean", math.nan))
            })

# --- Save results ---
df = pd.DataFrame(results)

if not df.empty:
    # GFLOPS = 2*N^3 / (time * 1e9)
    df["gflops_best"] = (2 * (df["size"]**3)) / (df["best"] * 1e9)
    df["gflops_mean"] = (2 * (df["size"]**3)) / (df["mean"] * 1e9)

    # Compute % difference vs native
    for N in sizes:
        try:
            native_row = df[(df["impl"] == "native") & (df["size"] == N)].iloc[0]
            for impl in df["impl"].unique():
                if impl == "native":
                    continue
                row = df[(df["impl"] == impl) & (df["size"] == N)]
                if not row.empty:
                    i = row.index[0]
                    df.loc[i, "perf_diff_best_%"] = (
                        (native_row["best"] / df.loc[i, "best"] - 1) * 100
                    )
                    df.loc[i, "perf_diff_mean_%"] = (
                        (native_row["mean"] / df.loc[i, "mean"] - 1) * 100
                    )
        except Exception:
            pass

    df.to_csv(workdir / "benchmark_results.csv", index=False)
    print(df)

    # --- Plots ---

    # Execution time
    plt.figure(figsize=(8, 5))
    for impl, g in df.groupby("impl"):
        plt.plot(g["size"], g["mean"], marker='o', label=impl)
    plt.xlabel("Matrix size (N)")
    plt.ylabel("Mean execution time (s)")
    plt.title("Matrix multiplication performance (time)")
    plt.legend()
    plt.savefig(workdir / "benchmark_plot_time.png", dpi=150)

    # GFLOPS
    plt.figure(figsize=(8, 5))
    for impl, g in df.groupby("impl"):
        plt.plot(g["size"], g["gflops_mean"], marker='o', label=impl)
    plt.xlabel("Matrix size (N)")
    plt.ylabel("Performance (GFLOPS)")
    plt.title("Matrix multiplication performance (GFLOPS)")
    plt.legend()
    plt.savefig(workdir / "benchmark_plot_gflops.png", dpi=150)

    # % Difference vs Native
    plt.figure(figsize=(8, 5))
    for impl, g in df.groupby("impl"):
        if impl == "native":
            continue
        plt.plot(g["size"], g["perf_diff_mean_%"], marker='o', label=impl)
    plt.axhline(0, color="black", linestyle="--")
    plt.xlabel("Matrix size (N)")
    plt.ylabel("Performance difference vs Native (%)")
    plt.title("WASM vs Native Performance (% faster/slower)")
    plt.legend()
    plt.savefig(workdir / "benchmark_plot_diff.png", dpi=150)

    print(f"\nSaved results to {workdir/'benchmark_results.csv'}")
    print(f"Saved plots to {workdir/'benchmark_plot_time.png'}, "
          f"{workdir/'benchmark_plot_gflops.png'} and {workdir/'benchmark_plot_diff.png'}")

else:
    print("⚠️ No results recorded. Check if binaries ran correctly.")
