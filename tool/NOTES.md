# OrthoLoom Technical Notes

## Algorithm

**OrthoLoom** (`version 0.1.0`) partitions protein sequences from multiple genomes into root-level orthogroups—sets of genes descended from a single ancestral gene at the last common ancestor (LCA) of the input genomes. It separates pre-LCA duplications (ancient out-paralogs) into distinct orthogroups while grouping post-LCA duplications (both terminal within-species in-paralogs and internal clade-specific duplications/co-orthologs) together with their single-copy orthologs.

### Adaptive K-mer Seed Indexing and Poisson Z-Score Prefiltering
To avoid quadratic all-vs-all dynamic programming across large multi-genome datasets, OrthoLoom builds a Compressed Sparse Row (CSR) inverted index over exact and spaced reduced-alphabet k-mers:
- **Small/Medium Scale (`total_residues < 5,000,000`)**: Indexes exact canonical 4-mers ($20^4 = 160,000$ buckets) and two spaced 5-mer patterns (`110111` and `111011`, $13^5 = 371,293$ buckets each) over a 13-class physicochemical amino acid alphabet (`A`, `G`, `C`, `DE`, `NQ`, `FY`, `W`, `H`, `IV`, `LM`, `KR`, `P`, `ST`).
- **Large Scale (`total_residues >= 5,000,000`)**: Indexes exact 5-mers ($20^5 = 3,200,000$ buckets) and two spaced 6-mer patterns (`1110111` and `1101111`, $11^6 = 1,771,561$ buckets each) over an 11-class reduced alphabet so inverted lists remain sparse at hundred-genome scale.
- **Length-Product Poisson Z-Score**: Rather than applying a flat shared-seed threshold (which admits random hits between long multi-domain proteins and drops short proteins), OrthoLoom estimates the empirical background seed match rate per residue pair $\lambda$ directly from the bucket size distribution:
  $$\lambda = 0.85 \cdot \frac{\sum_{b: |\text{bucket}_b| \le C_{\max}} \binom{|\text{bucket}_b|}{2}}{\frac{1}{2}\left(\sum_{i} L_i\right)^2}$$
  For each candidate pair $(i, j)$ with $j > i$ sharing $c \ge 2$ deduplicated seeds, OrthoLoom computes the Poisson Z-score $Z(i, j) = \frac{c - \lambda L_i L_j}{\sqrt{\lambda L_i L_j + 1}}$ and retains candidates with $Z(i, j) \ge Z_{\min}$ (capped at the top $\max(256, 3S)$ candidates by $Z$-score per query).

### 16-Way Inter-Sequence AVX2 Smith-Waterman Alignment
Surviving candidate targets for each query protein $i$ are sorted by target sequence length so that each batch of 16 targets has nearly uniform length. OrthoLoom transposes each batch of 16 targets into 16-byte SIMD lanes and executes 16 simultaneous local Smith-Waterman alignments (`BLOSUM62` substitution matrix, affine gap penalties: gap open $= 11$, gap extend $= 1$) using 256-bit AVX2 `int16_t` vector instructions (`_mm256_shuffle_epi8` / `_mm_shuffle_epi8` split-table substitution lookup without memory gathers). A scalar fallback is included for non-AVX2 builds or scores saturating `int16_t`.

### Truncation-Aware Self-Score and Phylogenetic Normalization
For each protein $i$, OrthoLoom computes its composition-exact self-alignment score $S_{\text{self}}(i) = \sum_{p} \text{BLOSUM62}(i[p], i[p])$. Given local alignment score $\text{sw}(i, j)$ between proteins $i$ and $j$, let $s_{\min} = \min(S_{\text{self}}(i), S_{\text{self}}(j))$ and $s_{\max} = \max(S_{\text{self}}(i), S_{\text{self}}(j))$. OrthoLoom computes:
1. **Asymmetric length-normalized similarity**:
   $$\text{norm}(i, j) = \frac{\text{sw}(i, j)}{s_{\min}^{0.65} s_{\max}^{0.35}}$$
   Using exponent $0.65$ on the shorter sequence and $0.35$ on the longer sequence prevents moderately truncated or domain-deleted orthologs from losing reciprocal best hits to full-length ancient out-paralogs while still penalizing short domain matches between long multi-domain proteins.
2. **Fragment self-coverage**:
   $$\text{fcov}(i, j) = \frac{\text{sw}(i, j)}{s_{\min}}$$
   used to recover severely truncated gene fragments.

### Orthogroup Graph Construction, Bridge Pruning, and Hierarchical Clade Merging
1. **Core Ortholog & Terminal In-Paralog Graph**:
   - Across every pair of distinct genomes $(s_1, s_2)$, OrthoLoom identifies Reciprocal Best Hits (RBHs) with $\text{sw}(u, v) \ge 40$ and $\text{norm}(u, v) \ge 0.05$.
   - The median RBH normalized score between species $s_1$ and $s_2$ defines the pairwise species similarity $M(s_1, s_2)$ and evolutionary distance $d(s_1, s_2) = -\ln(\text{clamp}(M(s_1, s_2), 0.01, 0.999))$.
   - Within each genome $s$, pairs $(u, v)$ with $\text{sw}(u, v) \ge 80$ and $\text{norm}(u, v) \ge 0.98 \cdot \max(\max_{x: s_x \neq s} \text{norm}(u, x), \max_{y: s_y \neq s} \text{norm}(v, y))$ are united as terminal species-specific in-paralogs.
2. **Reciprocal-Gene-Loss Out-Paralog Bridge Pruning**:
   - When reciprocal differential gene loss occurs between two ancient out-paralog families in species $s_u$ and $s_v$, a false RBH edge $(u, v)$ can form. OrthoLoom normalizes RBH edge weights by species-pair similarity $w(u, v) = \text{norm}(u, v) / M(s_u, s_v)$ and prunes any RBH edge $(u, v)$ between nodes of degree $\ge 3$ that has zero shared RBH neighbors ($N(u) \cap N(v) = \emptyset$), at least one conflicting witness species ($s \in S(N(u) \setminus \{v\}) \cap S(N(v) \setminus \{u\})$ with non-co-clustered paralogs), sparse cross-neighborhood connectivity ($\text{cross\_edges} \times 3 \le \text{conflict\_sp}$), and anomalous edge weight $w(u, v) < 0.85 \min(\text{median}(w_u), \text{median}(w_v))$.
3. **Species Hierarchy and Multi-Pass Co-Ortholog / Fragment Merging**:
   - OrthoLoom infers the root species bipartition ($L$ vs $R$) via $O(S^2)$ UPGMA on $M(s_1, s_2)$ and computes the characteristic root evolutionary distance $d_{\text{root}}$ (75th percentile of pairwise species distances).
   - For each multi-species RBH component $A$, OrthoLoom computes its characteristic family conservation level $W_{\text{p25}}(A)$ (25th percentile of deep cross-species RBH normalized scores in $A$).
   - Over up to 4 hierarchical passes, any component $B$ that does not span the root bipartition ($S(B) \subseteq L$ or $S(B) \subseteq R$) and is confined to a post-root subclade ($\text{diam}(S(B)) < 0.75 \, d_{\text{root}}$) searches for its strongest homolog in a multi-species component $A$ outside $S(B)$ ($\text{sw} \ge 75$). $B$ is merged into $A$ if either $\text{norm}(B, A) \ge \max(0.10, 0.45 \, W_{\text{p25}}(A))$ (clade-specific post-root duplication / co-ortholog) or $|B| = 1$ and $\text{fcov}(B, A) \ge \max(0.45, 0.70 \, W_{\text{p25}}(A))$ (truncated gene fragment).

## Workflow

1. **Inputs**:
   - `<proteomes.tar>`: Uncompressed tar archive containing one `*.faa` protein FASTA file per genome.
   - `<out.tsv>`: Output file path for two-column tab-separated assignments (`group_id` and `protein_id`).
   - `<threads>`: Number of CPU threads.
2. **Entrypoints and Source Files**:
   - `orthologs/build.sh`: Compiles `orthologs/src/ortholoom.cpp` into `orthologs/ortholoom` using `g++ -O3 -march=native -std=c++17 -fopenmp -pthread`.
   - `orthologs/run.sh`: Invokes `orthologs/build.sh` if the binary is not yet built, then executes `orthologs/ortholoom <proteomes.tar> <out.tsv> <threads>`.
   - `orthologs/src/ortholoom.cpp`: Single-file C++17 implementation performing all pipeline stages:
     - **Stage 1 (`parse_tar`)**: Streams `<proteomes.tar>` directly in memory, sorts `.faa` genome members deterministically by filename, parses protein IDs and sequences, and precomputes `BLOSUM62` self-scores.
     - **Stage 2 (`extract_seeds` & CSR index)**: Extracts deduplicated exact and spaced reduced-alphabet k-mers, constructs the CSR inverted list `inv_prot`, and computes empirical $\lambda$.
     - **Stage 3 (`sw_avx2_16` / `sw_scalar_one`)**: Evaluates Poisson Z-score candidate pairs per query and runs length-sorted 16-way AVX2 Smith-Waterman alignment.
     - **Stage 4 (Graph Partitioning)**: Extracts per-species best hits, builds the RBH + terminal in-paralog graph, prunes reciprocal-loss bridges, runs $O(S^2)$ UPGMA on the species similarity matrix, and performs multi-pass clade co-ortholog and fragment merging.
     - **Stage 5 (Output Formatting)**: Assigns deterministic sequential IDs (`OG000001`, `OG000002`, ...) in input protein order and writes `<out.tsv>`.
   - `orthologs/tool.json`: Declares tool metadata (`"name": "OrthoLoom"`, `"version": "0.1.0"`, CPU protein execution profile).

## References

1. Emms, D. M., & Kelly, S. (2015). OrthoFinder: solving fundamental biases in whole genome comparisons dramatically improves orthogroup inference accuracy. *Genome Biology*, 16(1), 157.
2. Remm, M., Storm, C. E., & Sonnhammer, E. L. (2001). Automatic clustering of orthologs and in-paralogs from pairwise species comparisons. *Journal of Molecular Biology*, 314(5), 1041-1052.
3. Smith, T. F., & Waterman, M. S. (1981). Identification of common molecular subsequences. *Journal of Molecular Biology*, 147(1), 195-197.
4. Farrar, M. (2007). Striped Smith-Waterman speeds database searches six times over other SIMD implementations. *Bioinformatics*, 23(2), 156-161.
5. Murphy, L. R., Wallqvist, A., & Levy, R. M. (2000). Simplified amino acid alphabets for protein fold recognition and implications for folding. *Protein Engineering*, 13(3), 149-152.

## Development results

All development evaluations were performed on the supplied development dataset `../dev/mini` (6 genomes, 626 proteins, 100 reference orthogroups) using 8 CPU threads on an AMD EPYC 7543 processor.

### Commands Executed
Build, timed execution, and official self-scoring commands run from `work/`:
```sh
./orthologs/build.sh
/usr/bin/time -v ./orthologs/run.sh ../dev/mini/proteomes.tar dev_mini_out.tsv 8
python3 - <<'PY'
import runpy
from pathlib import Path

score_run = runpy.run_path("../score.py")["score_run"]
dev = Path("../dev/mini")
print(score_run(dev, Path("dev_mini_out.tsv"), dev, None))
PY
```

Determinism check across thread counts (1, 4, and 8 threads):
```sh
./orthologs/build.sh
./orthologs/run.sh ../dev/mini/proteomes.tar out_t1.tsv 1
./orthologs/run.sh ../dev/mini/proteomes.tar out_t4.tsv 4
./orthologs/run.sh ../dev/mini/proteomes.tar out_t8.tsv 8
sha256sum out_t1.tsv out_t4.tsv out_t8.tsv
```

### Measured Progression on `../dev/mini`

| Iteration / Configuration | `weighted_pair_f1` | Precision | Recall | Predicted Groups | Exact Families (`/100`) | Split Only | Fused Only | Wall Time (8 threads) | Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline singleton assignment | `0.0000` | `0.0000` | `0.0000` | 626 | 0 | 100 | 0 | `0.01 s` | `4.1 MB` |
| Pure RBH (`alpha = 0.50` symmetric norm) | `0.9174` | `1.0000` | `0.8474` | 131 | 71 | 29 | 0 | `0.69 s` | `18.0 MB` |
| Pure RBH (`alpha = 0.65` truncation-aware norm) | `0.9193` | `1.0000` | `0.8506` | 130 | 72 | 28 | 0 | `0.69 s` | `18.0 MB` |
| Full OrthoLoom (CSR Z-filter + 16-way AVX2 SW + bridge pruning + clade/fragment merging) | `1.0000` | `1.0000` | `1.0000` | 100 | 100 | 0 | 0 | `0.19 s` | `18.4 MB` |

- **Determinism**: Output SHA-256 (`281c1bd8217aa5ebaa27c52053e4d88195ec8bbf00b6ac68d96b2228196724c0`) is bit-for-bit identical across 1, 4, and 8 threads.
- **Unmeasured items**: Performance on hidden evaluation datasets and external reference tools (OrthoFinder, Proteinortho, Broccoli, SonicParanoid, OrthoHMM, DIAMOND DeepClust, MMseqs2 Linclust) was not measured because hidden evaluation datasets and external competing tools are not present in the development environment. GPU execution was not measured because no GPU is allocated in this run class.

## Limits

- **Hardware / Execution Profile**: Supports `"device": "cpu"` and `"sequence_type": "protein"` only. GPU acceleration is not implemented because no GPU is provided in this run environment.
- **Input Format**: Requires an uncompressed POSIX/USTAR `.tar` archive containing flat `.faa` protein FASTA files with unique protein IDs. Compressed `.tar.gz` archives or nucleotide FASTA inputs are not supported.
- **Extreme Divergence / Short Fragments**: Extremely short fragments (`< 25` amino acids) or highly divergent homologs sharing fewer than 2 exact/spaced reduced-alphabet k-mers cannot pass the two-hit seed filter and will be emitted as singletons.
- **Ancient Duplications with Complete Outgroup Extinction**: If a pre-LCA duplication lost one copy across an entire basal sub-tree and retained both copies only inside a young clade with high sequence conservation, the surviving clade-restricted copy cannot be topological-distinguished from a post-LCA clade-specific duplication without an external species tree.
