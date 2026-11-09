#!/bin/bash
# Why T2's O1 runs are slower than speed.md: row 0 of PhishingWebsites at N = 1024,
# today's v2 query, under the setting of o1.sbatch (16 threads, no binding) and under
# that of speed.md (16 threads bound to cores 0-15, --localalloc), in one job, with the
# binary of T2 and with that of scripts/prof (5185cd3 and the ZKTFM_PROFILE timers),
# with and without ZKTFM_PROFILE; then the socket's memory interleaved, 32 threads on
# their cores, the whole node unbound, 16 threads on the 24 cores of NUMA node 0 and
# 16 threads on 16 cores spread over the 8 NUMA nodes. Then the TACO query of
# PhishingWebsites at N = 128, 1024 and 4096 (K_tot = 2, 11, 41 and 44), profiled,
# for its fixed cost. Three runs of each, the repeats interleaved.
#
#     sbatch scripts/t2/o1n_gap.sbatch
#SBATCH --job-name=t2-o1n-gap
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.out

source scripts/t2/o1n_common.sh
stage
PROFBIN=${PROFBIN:-$HOME/zktfm-prof-b2s/bin/zktfm}
echo "prof binary sha256 $(sha256sum "$PROFBIN" | cut -c 1-16)"
V2=(prove-online --dir "$ZKTFM_EXPORT_DIR_V2" --run PhishingWebsites_s0_N1024)
for rep in 1 2 3; do
  PROF=0 brun "v2-none-16-t2-noprof-$rep" 16 none -- "${V2[@]}"
  PROF=0 brun "v2-cores-16-t2-noprof-$rep" 16 cores -- "${V2[@]}"
  PROF=1 brun "v2-none-16-t2-prof-$rep" 16 none -- "${V2[@]}"
  PROF=1 brun "v2-cores-16-t2-prof-$rep" 16 cores -- "${V2[@]}"
  PROF=1 brun "v2-none-16-profbin-prof-$rep" 16 none "$PROFBIN" -- "${V2[@]}"
  PROF=1 brun "v2-cores-16-profbin-prof-$rep" 16 cores "$PROFBIN" -- "${V2[@]}"
  PROF=1 brun "v2-socket-16-t2-prof-$rep" 16 socket -- "${V2[@]}"
  PROF=1 brun "v2-node0-16-t2-prof-$rep" 16 node0 -- "${V2[@]}"
  PROF=1 brun "v2-spread-16-t2-prof-$rep" 16 spread -- "${V2[@]}"
  PROF=1 brun "v2-cores-32-t2-prof-$rep" 32 cores -- "${V2[@]}"
  PROF=1 brun "v2-none-192-t2-prof-$rep" 192 none -- "${V2[@]}"
  for r in PhishingWebsites_s0_N128_r1_m4096 PhishingWebsites_s0_N1024_r1_m4096 \
           PhishingWebsites_s0_N4096_r1_m4096 PhishingWebsites_s0_N4096_r1_m1024; do
    PROF=1 brun "taco-$r-cores-16-t2-prof-$rep" 16 cores -- prove-online --taco --run "$r"
  done
  PROF=1 brun "taco-PhishingWebsites_s0_N1024_r1_m4096-none-16-t2-prof-$rep" 16 none -- \
    prove-online --taco --run PhishingWebsites_s0_N1024_r1_m4096
done
echo "gap done"
