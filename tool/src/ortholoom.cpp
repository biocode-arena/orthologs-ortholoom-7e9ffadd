#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <omp.h>

#ifdef __AVX2__
#include <immintrin.h>
#endif

static const int8_t BLOSUM62[24][24] = {
    { 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0,-2,-1, 0,-4}, // A
    {-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3,-1, 0,-1,-4}, // R
    {-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3, 3, 0,-1,-4}, // N
    {-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3, 4, 1,-1,-4}, // D
    { 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1,-3,-3,-2,-4}, // C
    {-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2, 0, 3,-1,-4}, // Q
    {-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2, 1, 4,-1,-4}, // E
    { 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3,-1,-2,-1,-4}, // G
    {-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3, 0, 0,-1,-4}, // H
    {-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3,-3,-3,-1,-4}, // I
    {-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1,-4,-3,-1,-4}, // L
    {-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2, 0, 1,-1,-4}, // K
    {-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1,-3,-1,-1,-4}, // M
    {-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1,-3,-3,-1,-4}, // F
    {-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2,-2,-1,-2,-4}, // P
    { 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2, 0, 0, 0,-4}, // S
    { 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0,-1,-1, 0,-4}, // T
    {-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3,-4,-3,-2,-4}, // W
    {-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1,-3,-2,-1,-4}, // Y
    { 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4,-3,-2,-1,-4}, // V
    {-2,-1, 3, 4,-3, 0, 1,-1, 0,-3,-4, 0,-3,-3,-2, 0,-1,-4,-3,-3, 4, 1,-1,-4}, // B
    {-1, 0, 0, 1,-3, 3, 4,-2, 0,-3,-3, 1,-1,-3,-1, 0,-1,-3,-2,-2, 1, 4,-1,-4}, // Z
    { 0,-1,-1,-1,-2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-2, 0, 0,-2,-1,-1,-1,-1,-1,-4}, // X
    {-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4, 1}  // *
};

// 13-class reduced amino acid alphabet (A, G, C, DE, NQ, FY, W, H, IV, LM, KR, P, ST)
static const uint8_t RED13[24] = {
    0, 10, 4, 3, 2, 4, 3, 1, 7, 8, 9, 10, 9, 5, 11, 12, 12, 6, 5, 8, 3, 3, 12, 12
};

// 11-class reduced amino acid alphabet for large-scale 6-mer seeds
static const uint8_t RED11[24] = {
    0, 8, 3, 2, 1, 3, 2, 0, 5, 6, 7, 8, 7, 4, 9, 10, 10, 4, 4, 6, 2, 2, 10, 10
};

static inline uint8_t aa_to_idx(char c) {
    switch (c) {
        case 'A': case 'a': return 0;
        case 'R': case 'r': return 1;
        case 'N': case 'n': return 2;
        case 'D': case 'd': return 3;
        case 'C': case 'c': return 4;
        case 'Q': case 'q': return 5;
        case 'E': case 'e': return 6;
        case 'G': case 'g': return 7;
        case 'H': case 'h': return 8;
        case 'I': case 'i': return 9;
        case 'L': case 'l': return 10;
        case 'K': case 'k': return 11;
        case 'M': case 'm': return 12;
        case 'F': case 'f': return 13;
        case 'P': case 'p': return 14;
        case 'S': case 's': return 15;
        case 'T': case 't': return 16;
        case 'W': case 'w': return 17;
        case 'Y': case 'y': return 18;
        case 'V': case 'v': return 19;
        case 'B': case 'b': return 20;
        case 'Z': case 'z': return 21;
        default: return 22;
    }
}

struct Protein {
    std::string id;
    std::vector<uint8_t> seq;
    int species_id;
    int self_score;
    double pow_s065;
    double pow_s035;
};

static bool parse_tar(const std::string& tar_path, std::vector<Protein>& proteins, int& num_species) {
    std::ifstream in(tar_path, std::ios::binary);
    if (!in) return false;

    struct RawMember {
        std::string name;
        std::string content;
    };
    std::vector<RawMember> members;

    char header[512];
    while (in.read(header, 512)) {
        bool all_zero = true;
        for (int i = 0; i < 512; ++i) {
            if (header[i] != 0) { all_zero = false; break; }
        }
        if (all_zero) break;

        std::string name(header, strnlen(header, 100));
        if (header[345] != 0) {
            std::string prefix(header + 345, strnlen(header + 345, 155));
            name = prefix + "/" + name;
        }
        char typeflag = header[156];
        long long size = 0;
        if (static_cast<unsigned char>(header[124]) & 0x80) {
            for (int i = 125; i < 136; ++i) {
                size = (size << 8) | static_cast<unsigned char>(header[i]);
            }
        } else {
            for (int i = 124; i < 136; ++i) {
                if (header[i] >= '0' && header[i] <= '7') {
                    size = (size << 3) + (header[i] - '0');
                }
            }
        }

        bool is_reg = (typeflag == '0' || typeflag == '\0');
        bool is_faa = (name.size() >= 4 && name.compare(name.size() - 4, 4, ".faa") == 0);

        if (is_reg && is_faa && size > 0) {
            std::string content(size, '\0');
            if (!in.read(&content[0], size)) return false;
            members.push_back({std::move(name), std::move(content)});
            long long pad = (512 - (size % 512)) % 512;
            if (pad > 0) in.seekg(pad, std::ios::cur);
        } else {
            long long skip = ((size + 511) / 512) * 512;
            if (skip > 0) in.seekg(skip, std::ios::cur);
        }
    }

    std::sort(members.begin(), members.end(), [](const RawMember& a, const RawMember& b) {
        return a.name < b.name;
    });

    num_species = static_cast<int>(members.size());
    for (int sp_id = 0; sp_id < num_species; ++sp_id) {
        const std::string& content = members[sp_id].content;
        size_t pos = 0;
        while (pos < content.size()) {
            while (pos < content.size() && content[pos] != '>') pos++;
            if (pos >= content.size()) break;
            pos++;
            size_t line_end = content.find('\n', pos);
            if (line_end == std::string::npos) line_end = content.size();
            size_t id_start = pos;
            while (id_start < line_end && std::isspace(static_cast<unsigned char>(content[id_start]))) id_start++;
            size_t id_end = id_start;
            while (id_end < line_end && !std::isspace(static_cast<unsigned char>(content[id_end]))) id_end++;
            std::string pid = content.substr(id_start, id_end - id_start);

            pos = (line_end < content.size()) ? line_end + 1 : content.size();
            std::vector<uint8_t> seq;
            while (pos < content.size() && content[pos] != '>') {
                size_t next_nl = content.find('\n', pos);
                if (next_nl == std::string::npos) next_nl = content.size();
                for (size_t k = pos; k < next_nl; ++k) {
                    unsigned char c = static_cast<unsigned char>(content[k]);
                    if (!std::isspace(c)) {
                        seq.push_back(aa_to_idx(static_cast<char>(c)));
                    }
                }
                pos = (next_nl < content.size()) ? next_nl + 1 : content.size();
            }
            if (!pid.empty()) {
                Protein p;
                p.id = std::move(pid);
                p.species_id = sp_id;
                int self_s = 0;
                for (uint8_t a : seq) self_s += BLOSUM62[a][a];
                if (self_s < 1) self_s = 1;
                p.self_score = self_s;
                p.pow_s065 = std::pow(static_cast<double>(self_s), 0.65);
                p.pow_s035 = std::pow(static_cast<double>(self_s), 0.35);
                p.seq = std::move(seq);
                proteins.push_back(std::move(p));
            }
        }
    }
    return !proteins.empty();
}

static inline int sw_scalar_one(const uint8_t* __restrict__ a, int n,
                                const uint8_t* __restrict__ b, int m,
                                int* __restrict__ H, int* __restrict__ F) {
    if (n == 0 || m == 0) return 0;
    for (int j = 0; j <= m; ++j) {
        H[j] = 0;
        F[j] = -16000;
    }
    int max_score = 0;
    for (int i = 0; i < n; ++i) {
        const int8_t* row = BLOSUM62[a[i]];
        int h_diag = 0;
        int e = -16000;
        for (int j = 1; j <= m; ++j) {
            int h_up = H[j];
            e = std::max(e - 1, H[j - 1] - 11);
            int f = std::max(F[j] - 1, h_up - 11);
            F[j] = f;
            int h_cur = std::max({0, h_diag + static_cast<int>(row[b[j - 1]]), e, f});
            H[j] = h_cur;
            h_diag = h_up;
            if (h_cur > max_score) max_score = h_cur;
        }
    }
    return max_score;
}

#ifdef __AVX2__
static inline void sw_avx2_16(const uint8_t* __restrict__ query, int qlen,
                              const uint8_t* __restrict__ t_packed, int max_tlen,
                              void* __restrict__ H_raw, void* __restrict__ F_raw,
                              int16_t* __restrict__ out_scores) {
    if (qlen == 0 || max_tlen == 0) {
        for (int k = 0; k < 16; ++k) out_scores[k] = 0;
        return;
    }
    __m256i* __restrict__ H = static_cast<__m256i*>(H_raw);
    __m256i* __restrict__ F = static_cast<__m256i*>(F_raw);

    const __m256i v_gap_open = _mm256_set1_epi16(11);
    const __m256i v_gap_ext  = _mm256_set1_epi16(1);
    const __m256i v_zero     = _mm256_setzero_si256();
    const __m256i v_neg_inf  = _mm256_set1_epi16(-16000);
    const __m128i v16        = _mm_set1_epi8(16);
    const __m128i v15        = _mm_set1_epi8(15);

    for (int j = 0; j < max_tlen; ++j) {
        _mm256_storeu_si256(H + j, v_zero);
        _mm256_storeu_si256(F + j, v_neg_inf);
    }
    __m256i max_v = v_zero;
    const __m128i* __restrict__ t_ptr = reinterpret_cast<const __m128i*>(t_packed);

    for (int i = 0; i < qlen; ++i) {
        int a = query[i];
        alignas(16) int8_t r_lo[16], r_hi[16];
        for (int c = 0; c < 16; ++c) r_lo[c] = BLOSUM62[a][c];
        for (int c = 0; c < 7; ++c)  r_hi[c] = BLOSUM62[a][16 + c];
        for (int c = 7; c < 16; ++c) r_hi[c] = -50;

        __m128i lut_lo = _mm_load_si128(reinterpret_cast<const __m128i*>(r_lo));
        __m128i lut_hi = _mm_load_si128(reinterpret_cast<const __m128i*>(r_hi));

        __m256i h_diag = v_zero;
        __m256i h_left = v_zero;
        __m256i e = v_neg_inf;

        for (int j = 0; j < max_tlen; ++j) {
            __m128i b = _mm_loadu_si128(t_ptr + j);
            __m128i sub_lo = _mm_shuffle_epi8(lut_lo, b);
            __m128i sub_hi = _mm_shuffle_epi8(lut_hi, _mm_sub_epi8(b, v16));
            __m128i sub8 = _mm_blendv_epi8(sub_lo, sub_hi, _mm_cmpgt_epi8(b, v15));
            __m256i sub16 = _mm256_cvtepi8_epi16(sub8);

            __m256i h_up = _mm256_loadu_si256(H + j);
            __m256i f_up = _mm256_loadu_si256(F + j);
            e = _mm256_max_epi16(_mm256_sub_epi16(e, v_gap_ext), _mm256_sub_epi16(h_left, v_gap_open));
            __m256i f = _mm256_max_epi16(_mm256_sub_epi16(f_up, v_gap_ext), _mm256_sub_epi16(h_up, v_gap_open));
            _mm256_storeu_si256(F + j, f);

            __m256i h_cur = _mm256_add_epi16(h_diag, sub16);
            h_cur = _mm256_max_epi16(v_zero, _mm256_max_epi16(h_cur, _mm256_max_epi16(e, f)));
            _mm256_storeu_si256(H + j, h_cur);
            h_diag = h_up;
            h_left = h_cur;
            max_v = _mm256_max_epi16(max_v, h_cur);
        }
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_scores), max_v);
}
#endif

static void extract_seeds(const std::vector<uint8_t>& s, int mode, std::vector<uint32_t>& out) {
    out.clear();
    int L = static_cast<int>(s.size());
    if (mode == 0) {
        const uint32_t B1 = 160000;
        const uint32_t B2 = 371293;
        for (int p = 0; p + 3 < L; ++p) {
            if (s[p] < 20 && s[p+1] < 20 && s[p+2] < 20 && s[p+3] < 20) {
                uint32_t h = ((s[p]*20u + s[p+1])*20u + s[p+2])*20u + s[p+3];
                out.push_back(h);
            }
        }
        for (int p = 0; p + 5 < L; ++p) {
            uint32_t h1 = B1 + ((((RED13[s[p]]*13u + RED13[s[p+1]])*13u + RED13[s[p+3]])*13u + RED13[s[p+4]])*13u + RED13[s[p+5]]);
            uint32_t h2 = B1 + B2 + ((((RED13[s[p]]*13u + RED13[s[p+1]])*13u + RED13[s[p+2]])*13u + RED13[s[p+4]])*13u + RED13[s[p+5]]);
            out.push_back(h1);
            out.push_back(h2);
        }
    } else {
        const uint32_t B1 = 3200000;
        const uint32_t B2 = 1771561;
        for (int p = 0; p + 4 < L; ++p) {
            if (s[p] < 20 && s[p+1] < 20 && s[p+2] < 20 && s[p+3] < 20 && s[p+4] < 20) {
                uint32_t h = (((s[p]*20u + s[p+1])*20u + s[p+2])*20u + s[p+3])*20u + s[p+4];
                out.push_back(h);
            }
        }
        for (int p = 0; p + 6 < L; ++p) {
            uint32_t h1 = B1 + (((((RED11[s[p]]*11u + RED11[s[p+1]])*11u + RED11[s[p+2]])*11u + RED11[s[p+4]])*11u + RED11[s[p+5]])*11u + RED11[s[p+6]]);
            uint32_t h2 = B1 + B2 + (((((RED11[s[p]]*11u + RED11[s[p+1]])*11u + RED11[s[p+3]])*11u + RED11[s[p+4]])*11u + RED11[s[p+5]])*11u + RED11[s[p+6]]);
            out.push_back(h1);
            out.push_back(h2);
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
}

struct HitEdge {
    uint32_t target;
    int32_t sw;
    float norm;
};

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <proteomes.tar> <out.tsv> <threads>\n";
        return 1;
    }
    std::string tar_path = argv[1];
    std::string out_path = argv[2];
    int threads = std::max(1, std::atoi(argv[3]));
    omp_set_num_threads(threads);

    std::vector<Protein> prots;
    int num_sp = 0;
    if (!parse_tar(tar_path, prots, num_sp)) {
        std::cerr << "Failed to read proteomes from " << tar_path << "\n";
        return 1;
    }

    const int N = static_cast<int>(prots.size());
    if (N == 0) return 1;

    long long total_res = 0;
    int global_max_len = 0;
    for (int i = 0; i < N; ++i) {
        int L = static_cast<int>(prots[i].seq.size());
        total_res += L;
        if (L > global_max_len) global_max_len = L;
    }

    int seed_mode = (total_res < 5000000LL) ? 0 : 1;
    uint32_t total_buckets = (seed_mode == 0) ? (160000u + 2u * 371293u) : (3200000u + 2u * 1771561u);

    // Cache per-protein seeds when total residues <= 50,000,000 (~600 MB max) to avoid re-extraction
    bool cache_seeds = (total_res <= 50000000LL);
    std::vector<std::vector<uint32_t>> cached_sd;
    if (cache_seeds) cached_sd.resize(N);

    std::vector<uint32_t> head(total_buckets + 1, 0);
    #pragma omp parallel num_threads(threads)
    {
        std::vector<uint32_t> sd;
        sd.reserve(global_max_len * 3);
        #pragma omp for schedule(dynamic, 64)
        for (int i = 0; i < N; ++i) {
            extract_seeds(prots[i].seq, seed_mode, sd);
            for (uint32_t h : sd) {
                #pragma omp atomic
                head[h + 1]++;
            }
            if (cache_seeds) {
                cached_sd[i] = sd;
            }
        }
    }

    for (uint32_t b = 1; b <= total_buckets; ++b) {
        head[b] += head[b - 1];
    }
    uint32_t total_seed_entries = head[total_buckets];
    double avg_bucket = static_cast<double>(total_seed_entries) / static_cast<double>(total_buckets);
    uint32_t max_bucket_cap = static_cast<uint32_t>(std::max(64.0, std::min(static_cast<double>(N), 20.0 * avg_bucket + 48.0)));

    std::vector<uint32_t> write_pos = head;
    std::vector<uint32_t> inv_prot(total_seed_entries);
    if (cache_seeds) {
        // Sequential deterministic fill from cached_sd (super fast, no sort needed!)
        for (int i = 0; i < N; ++i) {
            for (uint32_t h : cached_sd[i]) {
                inv_prot[write_pos[h]++] = static_cast<uint32_t>(i);
            }
        }
    } else {
        #pragma omp parallel num_threads(threads)
        {
            std::vector<uint32_t> sd;
            sd.reserve(global_max_len * 3);
            #pragma omp for schedule(dynamic, 64)
            for (int i = 0; i < N; ++i) {
                extract_seeds(prots[i].seq, seed_mode, sd);
                for (uint32_t h : sd) {
                    uint32_t pos;
                    #pragma omp atomic capture
                    pos = write_pos[h]++;
                    inv_prot[pos] = static_cast<uint32_t>(i);
                }
            }
        }
        #pragma omp parallel for num_threads(threads) schedule(dynamic, 4096)
        for (uint32_t b = 0; b < total_buckets; ++b) {
            uint32_t st = head[b], en = head[b + 1];
            if (en - st > 1 && en - st <= max_bucket_cap) {
                std::sort(inv_prot.begin() + st, inv_prot.begin() + en);
            }
        }
    }
    write_pos.clear();
    write_pos.shrink_to_fit();

    double total_seed_pairs = 0.0;
    for (uint32_t b = 0; b < total_buckets; ++b) {
        uint32_t len = head[b + 1] - head[b];
        if (len > 1 && len <= max_bucket_cap) {
            total_seed_pairs += 0.5 * static_cast<double>(len) * static_cast<double>(len - 1);
        }
    }
    double denom_res_pairs = std::max(1.0, 0.5 * static_cast<double>(total_res) * static_cast<double>(total_res));
    double emp_lambda = 0.85 * (total_seed_pairs / denom_res_pairs);
    if (emp_lambda < 1e-9) emp_lambda = 1e-9;

    int max_cands_per_query = std::max(256, 3 * num_sp);
    double z_thresh = (N <= 2000) ? 0.65 : 1.0;

    std::vector<std::vector<HitEdge>> upper_hits(N);

    #pragma omp parallel num_threads(threads)
    {
        std::vector<uint16_t> counts(N, 0);
        std::vector<uint32_t> touched;
        touched.reserve(std::min(N, 16384));
        std::vector<uint32_t> local_sd;
        if (!cache_seeds) local_sd.reserve(global_max_len * 3);

        struct Cand {
            uint32_t id;
            float z;
        };
        std::vector<Cand> cands;
        cands.reserve(1024);
        std::vector<uint32_t> align_list;
        align_list.reserve(1024);

        std::vector<int> sH(global_max_len + 1), sF(global_max_len + 1);
#ifdef __AVX2__
        std::vector<uint8_t> H_buf(global_max_len * 32);
        std::vector<uint8_t> F_buf(global_max_len * 32);
        std::vector<uint8_t> t_packed(global_max_len * 16);
        int16_t batch_scores[16];
#endif

        #pragma omp for schedule(dynamic, 4)
        for (int i = 0; i < N; ++i) {
            touched.clear();
            cands.clear();
            const std::vector<uint32_t>* sd_ptr = nullptr;
            if (cache_seeds) {
                sd_ptr = &cached_sd[i];
            } else {
                extract_seeds(prots[i].seq, seed_mode, local_sd);
                sd_ptr = &local_sd;
            }
            for (uint32_t h : *sd_ptr) {
                uint32_t st = head[h], en = head[h + 1];
                if (en - st > max_bucket_cap) continue;
                // Bucket is sorted ascending: scan backwards from end and break at j <= i
                for (int idx = static_cast<int>(en) - 1; idx >= static_cast<int>(st); --idx) {
                    uint32_t j = inv_prot[idx];
                    if (static_cast<int>(j) <= i) break;
                    if (counts[j] == 0) touched.push_back(j);
                    counts[j]++;
                }
            }

            double li = static_cast<double>(prots[i].seq.size());
            for (uint32_t j : touched) {
                uint16_t c = counts[j];
                counts[j] = 0;
                if (c >= 2) {
                    double lj = static_cast<double>(prots[j].seq.size());
                    double lam = emp_lambda * li * lj;
                    double z = (static_cast<double>(c) - lam) / std::sqrt(lam + 1.0);
                    if (z >= z_thresh) {
                        cands.push_back({j, static_cast<float>(z)});
                    }
                }
            }

            if (static_cast<int>(cands.size()) > max_cands_per_query) {
                std::partial_sort(cands.begin(), cands.begin() + max_cands_per_query, cands.end(),
                                  [](const Cand& a, const Cand& b) {
                                      return (a.z != b.z) ? (a.z > b.z) : (a.id < b.id);
                                  });
                cands.resize(max_cands_per_query);
            }

            align_list.resize(cands.size());
            for (size_t k = 0; k < cands.size(); ++k) align_list[k] = cands[k].id;
            std::sort(align_list.begin(), align_list.end(), [&](uint32_t a, uint32_t b) {
                return (prots[a].seq.size() != prots[b].seq.size())
                           ? (prots[a].seq.size() < prots[b].seq.size())
                           : (a < b);
            });

            std::vector<HitEdge> my_hits;
            const auto& qi_seq = prots[i].seq;
            int qlen = static_cast<int>(qi_seq.size());

#ifdef __AVX2__
            for (size_t b = 0; b < align_list.size(); b += 16) {
                int cnt = std::min<int>(16, static_cast<int>(align_list.size() - b));
                int mlen = static_cast<int>(prots[align_list[b + cnt - 1]].seq.size());
                for (int pos = 0; pos < mlen; ++pos) {
                    uint8_t* row = &t_packed[pos * 16];
                    for (int k = 0; k < cnt; ++k) {
                        const auto& tseq = prots[align_list[b + k]].seq;
                        row[k] = (pos < static_cast<int>(tseq.size())) ? tseq[pos] : 23;
                    }
                    for (int k = cnt; k < 16; ++k) row[k] = 23;
                }
                sw_avx2_16(qi_seq.data(), qlen, t_packed.data(), mlen, H_buf.data(), F_buf.data(), batch_scores);
                for (int k = 0; k < cnt; ++k) {
                    uint32_t j = align_list[b + k];
                    int sc = batch_scores[k];
                    if (sc >= 30000) {
                        sc = sw_scalar_one(qi_seq.data(), qlen, prots[j].seq.data(), static_cast<int>(prots[j].seq.size()), sH.data(), sF.data());
                    }
                    if (sc >= 35) {
                        double denom = (prots[i].self_score <= prots[j].self_score)
                                           ? (prots[i].pow_s065 * prots[j].pow_s035)
                                           : (prots[j].pow_s065 * prots[i].pow_s035);
                        float ns = static_cast<float>(sc / denom);
                        float frag_cov = static_cast<float>(sc) / static_cast<float>(std::min(prots[i].self_score, prots[j].self_score));
                        if (ns >= 0.05f || frag_cov >= 0.35f) {
                            my_hits.push_back({j, sc, ns});
                        }
                    }
                }
            }
#else
            for (uint32_t j : align_list) {
                int sc = sw_scalar_one(qi_seq.data(), qlen, prots[j].seq.data(), static_cast<int>(prots[j].seq.size()), sH.data(), sF.data());
                if (sc >= 35) {
                    double denom = (prots[i].self_score <= prots[j].self_score)
                                       ? (prots[i].pow_s065 * prots[j].pow_s035)
                                       : (prots[j].pow_s065 * prots[i].pow_s035);
                    float ns = static_cast<float>(sc / denom);
                    float frag_cov = static_cast<float>(sc) / static_cast<float>(std::min(prots[i].self_score, prots[j].self_score));
                    if (ns >= 0.05f || frag_cov >= 0.35f) {
                        my_hits.push_back({j, sc, ns});
                    }
                }
            }
#endif
            upper_hits[i] = std::move(my_hits);
        }
    }

    cached_sd.clear(); cached_sd.shrink_to_fit();
    head.clear(); head.shrink_to_fit();
    inv_prot.clear(); inv_prot.shrink_to_fit();

    // Build symmetric adjacency list of significant homolog hits per protein
    std::vector<std::vector<HitEdge>> all_hits(N);
    std::vector<uint32_t> deg(N, 0);
    for (int i = 0; i < N; ++i) {
        deg[i] += static_cast<uint32_t>(upper_hits[i].size());
        for (const auto& e : upper_hits[i]) {
            deg[e.target]++;
        }
    }
    for (int i = 0; i < N; ++i) all_hits[i].reserve(deg[i]);
    for (int i = 0; i < N; ++i) {
        for (const auto& e : upper_hits[i]) {
            all_hits[i].push_back(e);
            all_hits[e.target].push_back({static_cast<uint32_t>(i), e.sw, e.norm});
        }
        upper_hits[i].clear();
        upper_hits[i].shrink_to_fit();
    }
    upper_hits.clear();
    upper_hits.shrink_to_fit();

    struct SpBest {
        int sp;
        uint32_t target;
        int32_t sw;
        float norm;
    };
    std::vector<std::vector<SpBest>> best_per_sp(N);
    std::vector<float> max_cross_norm(N, 0.0f);

    #pragma omp parallel for num_threads(threads) schedule(dynamic, 64)
    for (int i = 0; i < N; ++i) {
        auto& hits = all_hits[i];
        int si = prots[i].species_id;
        float mc = 0.0f;
        for (const auto& e : hits) {
            if (prots[e.target].species_id != si && e.norm > mc) {
                mc = e.norm;
            }
        }
        max_cross_norm[i] = mc;

        std::sort(hits.begin(), hits.end(), [&](const HitEdge& a, const HitEdge& b) {
            int sa = prots[a.target].species_id;
            int sb = prots[b.target].species_id;
            if (sa != sb) return sa < sb;
            if (a.norm != b.norm) return a.norm > b.norm;
            return a.target < b.target;
        });

        std::vector<SpBest> sp_list;
        int last_sp = -1;
        for (const auto& e : hits) {
            int st = prots[e.target].species_id;
            if (st == si) continue;
            if (st != last_sp && e.norm >= 0.05f && e.sw >= 40) {
                sp_list.push_back({st, e.target, e.sw, e.norm});
                last_sp = st;
            }
        }
        best_per_sp[i] = std::move(sp_list);
    }

    auto find_best_in_sp = [&](int u, int s) -> const SpBest* {
        const auto& vec = best_per_sp[u];
        auto it = std::lower_bound(vec.begin(), vec.end(), s, [](const SpBest& a, int sp_val) {
            return a.sp < sp_val;
        });
        if (it != vec.end() && it->sp == s) return &(*it);
        return nullptr;
    };

    struct RBHEdge {
        uint32_t u;
        uint32_t v;
        float norm;
        float weight;
    };
    std::vector<RBHEdge> rbh_edges;
    for (int u = 0; u < N; ++u) {
        int su = prots[u].species_id;
        for (const auto& b : best_per_sp[u]) {
            uint32_t v = b.target;
            if (static_cast<int>(v) > u) {
                const SpBest* back = find_best_in_sp(static_cast<int>(v), su);
                if (back && back->target == static_cast<uint32_t>(u)) {
                    rbh_edges.push_back({static_cast<uint32_t>(u), v, b.norm, b.norm});
                }
            }
        }
    }

    std::vector<float> sp_sim(num_sp * num_sp, 0.5f);
    {
        std::unordered_map<uint64_t, std::vector<float>> pair_vals;
        for (const auto& e : rbh_edges) {
            int s1 = prots[e.u].species_id;
            int s2 = prots[e.v].species_id;
            if (s1 > s2) std::swap(s1, s2);
            uint64_t key = (static_cast<uint64_t>(s1) << 32) | static_cast<uint32_t>(s2);
            pair_vals[key].push_back(e.norm);
        }
        std::vector<float> all_meds;
        for (auto& kv : pair_vals) {
            auto& v = kv.second;
            std::sort(v.begin(), v.end());
            float med = v[v.size() / 2];
            int s1 = static_cast<int>(kv.first >> 32);
            int s2 = static_cast<int>(kv.first & 0xFFFFFFFFu);
            sp_sim[s1 * num_sp + s2] = sp_sim[s2 * num_sp + s1] = med;
            all_meds.push_back(med);
        }
        float default_med = 0.5f;
        if (!all_meds.empty()) {
            std::sort(all_meds.begin(), all_meds.end());
            default_med = all_meds[all_meds.size() / 2];
        }
        for (int s1 = 0; s1 < num_sp; ++s1) {
            sp_sim[s1 * num_sp + s1] = 1.0f;
            for (int s2 = s1 + 1; s2 < num_sp; ++s2) {
                uint64_t key = (static_cast<uint64_t>(s1) << 32) | static_cast<uint32_t>(s2);
                if (pair_vals.find(key) == pair_vals.end()) {
                    sp_sim[s1 * num_sp + s2] = sp_sim[s2 * num_sp + s1] = default_med;
                }
            }
        }
    }

    struct AdjEntry {
        uint32_t v;
        float weight;
    };
    std::vector<std::vector<AdjEntry>> rbh_adj(N);
    for (auto& e : rbh_edges) {
        int s1 = prots[e.u].species_id;
        int s2 = prots[e.v].species_id;
        float sim = std::max(0.05f, sp_sim[s1 * num_sp + s2]);
        e.weight = e.norm / sim;
        rbh_adj[e.u].push_back({e.v, e.weight});
        rbh_adj[e.v].push_back({e.u, e.weight});
    }
    for (int i = 0; i < N; ++i) {
        std::sort(rbh_adj[i].begin(), rbh_adj[i].end(), [](const AdjEntry& a, const AdjEntry& b) {
            return a.v < b.v;
        });
    }

    auto has_rbh_edge = [&](uint32_t a, uint32_t b) -> bool {
        const auto& vec = rbh_adj[a];
        auto it = std::lower_bound(vec.begin(), vec.end(), b, [](const AdjEntry& x, uint32_t val) {
            return x.v < val;
        });
        return (it != vec.end() && it->v == b);
    };

    std::vector<int> parent(N);
    std::iota(parent.begin(), parent.end(), 0);
    auto find_set = [&](int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    auto union_set = [&](int a, int b) {
        int ra = find_set(a), rb = find_set(b);
        if (ra != rb) {
            if (ra < rb) parent[rb] = ra;
            else parent[ra] = rb;
        }
    };

    // First unite strict terminal within-species in-paralogs (InParanoid rule)
    for (int i = 0; i < N; ++i) {
        int si = prots[i].species_id;
        for (const auto& e : all_hits[i]) {
            uint32_t j = e.target;
            if (static_cast<int>(j) > i && prots[j].species_id == si) {
                if (e.sw >= 80 && e.norm >= 0.15f) {
                    float req = 0.98f * std::max(max_cross_norm[i], max_cross_norm[j]);
                    if (e.norm >= req && req > 0.0f) {
                        union_set(i, static_cast<int>(j));
                    }
                }
            }
        }
    }

    // Prune reciprocal-gene-loss out-paralog bridge edges, unite remaining RBHs
    for (const auto& e : rbh_edges) {
        uint32_t u = e.u, v = e.v;
        const auto& nu = rbh_adj[u];
        const auto& nv = rbh_adj[v];
        bool prune = false;
        if (nu.size() >= 3 && nv.size() >= 3) {
            int shared_nbrs = 0;
            for (const auto& x : nu) {
                if (x.v != v && has_rbh_edge(x.v, v)) {
                    shared_nbrs++;
                    break;
                }
            }
            if (shared_nbrs == 0) {
                std::vector<std::pair<int, int>> sp_u, sp_v;
                std::vector<float> wu, wv;
                for (const auto& x : nu) {
                    if (x.v != v) {
                        sp_u.push_back({prots[x.v].species_id, find_set(static_cast<int>(x.v))});
                        wu.push_back(x.weight);
                    }
                }
                for (const auto& y : nv) {
                    if (y.v != u) {
                        sp_v.push_back({prots[y.v].species_id, find_set(static_cast<int>(y.v))});
                        wv.push_back(y.weight);
                    }
                }
                std::sort(sp_u.begin(), sp_u.end());
                std::sort(sp_v.begin(), sp_v.end());
                int conflict_sp = 0;
                size_t ia = 0, ib = 0;
                while (ia < sp_u.size() && ib < sp_v.size()) {
                    if (sp_u[ia].first == sp_v[ib].first) {
                        if (sp_u[ia].second != sp_v[ib].second) conflict_sp++;
                        ia++; ib++;
                    } else if (sp_u[ia].first < sp_v[ib].first) {
                        ia++;
                    } else {
                        ib++;
                    }
                }
                if (conflict_sp >= 1) {
                    int cross_edges = 0;
                    for (const auto& x : nu) {
                        if (x.v == v) continue;
                        for (const auto& y : nv) {
                            if (y.v == u) continue;
                            if (has_rbh_edge(x.v, y.v)) {
                                cross_edges++;
                            }
                        }
                    }
                    std::sort(wu.begin(), wu.end());
                    std::sort(wv.begin(), wv.end());
                    float med_u = wu[wu.size() / 2];
                    float med_v = wv[wv.size() / 2];
                    if (cross_edges * 3 <= conflict_sp && e.weight < 0.85f * std::min(med_u, med_v)) {
                        prune = true;
                    }
                }
            }
        }
        if (!prune) {
            union_set(static_cast<int>(u), static_cast<int>(v));
        }
    }

    // Compute evolutionary distance matrix d(s1, s2) = -ln(sp_sim(s1, s2)) and root distance d_root
    std::vector<float> sp_dist(num_sp * num_sp, 0.0f);
    std::vector<float> all_dists;
    for (int s1 = 0; s1 < num_sp; ++s1) {
        for (int s2 = s1 + 1; s2 < num_sp; ++s2) {
            float sim = std::max(0.01f, std::min(0.999f, sp_sim[s1 * num_sp + s2]));
            float d = -std::log(sim);
            sp_dist[s1 * num_sp + s2] = sp_dist[s2 * num_sp + s1] = d;
            all_dists.push_back(d);
        }
    }
    float d_root = 1.0f;
    if (!all_dists.empty()) {
        std::sort(all_dists.begin(), all_dists.end());
        size_t idx75 = (all_dists.size() * 3) / 4;
        if (idx75 >= all_dists.size()) idx75 = all_dists.size() - 1;
        d_root = all_dists[idx75];
    }

    // Fast O(S^2) UPGMA root split (root_L vs root_R)
    std::vector<bool> in_root_L(num_sp, false);
    if (num_sp >= 2) {
        std::vector<std::vector<int>> clusters(num_sp);
        std::vector<double> c_sum(num_sp * num_sp, 0.0);
        std::vector<int> c_sz(num_sp, 1);
        std::vector<bool> active(num_sp, true);
        for (int s = 0; s < num_sp; ++s) {
            clusters[s] = {s};
            for (int t = 0; t < num_sp; ++t) {
                c_sum[s * num_sp + t] = sp_sim[s * num_sp + t];
            }
        }
        int num_active = num_sp;
        while (num_active > 2) {
            int bi = -1, bj = -1;
            double best_avg = -1.0;
            for (int i = 0; i < num_sp; ++i) {
                if (!active[i]) continue;
                for (int j = i + 1; j < num_sp; ++j) {
                    if (!active[j]) continue;
                    double avg = c_sum[i * num_sp + j] / static_cast<double>(c_sz[i] * c_sz[j]);
                    if (avg > best_avg) {
                        best_avg = avg;
                        bi = i;
                        bj = j;
                    }
                }
            }
            if (bi == -1) break;
            clusters[bi].insert(clusters[bi].end(), clusters[bj].begin(), clusters[bj].end());
            clusters[bj].clear();
            c_sz[bi] += c_sz[bj];
            active[bj] = false;
            for (int k = 0; k < num_sp; ++k) {
                if (active[k] && k != bi) {
                    double s_val = c_sum[bi * num_sp + k] + c_sum[bj * num_sp + k];
                    c_sum[bi * num_sp + k] = c_sum[k * num_sp + bi] = s_val;
                }
            }
            num_active--;
        }
        for (int i = 0; i < num_sp; ++i) {
            if (active[i]) {
                for (int s : clusters[i]) in_root_L[s] = true;
                break;
            }
        }
    }

    // Multi-pass hierarchical post-root co-ortholog, clade duplication, and fragment merging
    for (int pass = 0; pass < 4; ++pass) {
        std::vector<std::vector<int>> comp_members(N);
        for (int i = 0; i < N; ++i) {
            comp_members[find_set(i)].push_back(i);
        }

        std::vector<float> comp_w_p25(N, 0.10f);
        std::vector<std::vector<int>> comp_sps(N);
        std::vector<float> comp_diam(N, 0.0f);
        std::vector<bool> comp_spans_root(N, false);

        for (int cid = 0; cid < N; ++cid) {
            const auto& mem = comp_members[cid];
            if (mem.empty()) continue;

            auto& c_sps = comp_sps[cid];
            c_sps.reserve(mem.size());
            bool has_L = false, has_R = false;
            for (int m : mem) {
                int s = prots[m].species_id;
                c_sps.push_back(s);
                if (in_root_L[s]) has_L = true;
                else has_R = true;
            }
            std::sort(c_sps.begin(), c_sps.end());
            c_sps.erase(std::unique(c_sps.begin(), c_sps.end()), c_sps.end());
            comp_spans_root[cid] = (has_L && has_R);

            float diam = 0.0f;
            for (size_t ia = 0; ia < c_sps.size(); ++ia) {
                for (size_t ib = ia + 1; ib < c_sps.size(); ++ib) {
                    float d = sp_dist[c_sps[ia] * num_sp + c_sps[ib]];
                    if (d > diam) diam = d;
                }
            }
            comp_diam[cid] = diam;

            if (mem.size() >= 2) {
                std::vector<float> deep_scores;
                std::vector<float> all_scores;
                for (int u : mem) {
                    for (const auto& e : rbh_adj[u]) {
                        int v = static_cast<int>(e.v);
                        if (v > u && find_set(v) == cid) {
                            int su = prots[u].species_id;
                            int sv = prots[v].species_id;
                            float ns = e.weight * sp_sim[su * num_sp + sv];
                            all_scores.push_back(ns);
                            if (sp_dist[su * num_sp + sv] >= 0.40f * d_root) {
                                deep_scores.push_back(ns);
                            }
                        }
                    }
                }
                auto& use_vec = (!deep_scores.empty()) ? deep_scores : all_scores;
                if (!use_vec.empty()) {
                    std::sort(use_vec.begin(), use_vec.end());
                    comp_w_p25[cid] = use_vec[use_vec.size() / 4];
                }
            }
        }

        struct MergeOp {
            int child_comp;
            int target_comp;
        };
        std::vector<MergeOp> merges;

        for (int cid = 0; cid < N; ++cid) {
            const auto& mem = comp_members[cid];
            if (mem.empty()) continue;

            const auto& c_sps = comp_sps[cid];
            bool spans_root = comp_spans_root[cid];
            float diam = comp_diam[cid];

            if (!spans_root && diam < 0.75f * d_root) {
                float best_ns = 0.0f;
                int32_t best_sw = 0;
                float best_frag_cov = 0.0f;
                int best_target = -1;

                for (int m : mem) {
                    for (const auto& e : all_hits[m]) {
                        int j = static_cast<int>(e.target);
                        int cj = find_set(j);
                        if (cj == cid) continue;
                        if (comp_sps[cj].size() < 2 || comp_sps[cj].size() < c_sps.size()) continue;
                        int sj = prots[j].species_id;
                        if (std::binary_search(c_sps.begin(), c_sps.end(), sj)) continue;
                        float fcov = static_cast<float>(e.sw) / static_cast<float>(std::min(prots[m].self_score, prots[j].self_score));
                        if (e.norm > best_ns || (e.norm == best_ns && e.sw > best_sw)) {
                            best_ns = e.norm;
                            best_sw = e.sw;
                            best_frag_cov = fcov;
                            best_target = cj;
                        }
                    }
                }

                if (best_target != -1 && best_sw >= 75) {
                    float w_target = comp_w_p25[best_target];
                    bool ok_norm = (best_ns >= 0.10f && best_ns >= 0.45f * w_target);
                    bool ok_frag = (mem.size() == 1 && best_frag_cov >= 0.45f && best_frag_cov >= 0.70f * w_target);
                    if (ok_norm || ok_frag) {
                        merges.push_back({cid, best_target});
                    }
                }
            }
        }

        if (merges.empty()) break;
        for (const auto& m : merges) {
            union_set(m.child_comp, m.target_comp);
        }
    }

    std::ofstream out(out_path);
    if (!out) {
        std::cerr << "Failed to open output file " << out_path << "\n";
        return 1;
    }
    std::vector<int> group_id_map(N, -1);
    int next_og = 1;
    std::string out_buf;
    out_buf.reserve(1 << 20);
    char num_buf[32];

    for (int i = 0; i < N; ++i) {
        int r = find_set(i);
        if (group_id_map[r] == -1) {
            group_id_map[r] = next_og++;
        }
        int og = group_id_map[r];
        int len = std::snprintf(num_buf, sizeof(num_buf), "OG%06d\t", og);
        out_buf.append(num_buf, len);
        out_buf.append(prots[i].id);
        out_buf.push_back('\n');
        if (out_buf.size() >= (1 << 20)) {
            out.write(out_buf.data(), out_buf.size());
            out_buf.clear();
        }
    }
    if (!out_buf.empty()) {
        out.write(out_buf.data(), out_buf.size());
    }
    out.close();
    return 0;
}
