// ncx_ssd.inc - 2nd/3rd-tier SSD persistence for NcxParkedConv (--conversation-cache-dir & --shared-prefix-dir)
#include <filesystem>
#include <algorithm>
#include <cstring>

namespace fs = std::filesystem;

struct NcxDiskEntry {
    std::string path;
    std::vector<std::vector<int>> ckpt_toks;
    std::vector<std::vector<NcxImgSig>> ckpt_imgs;
    uint64_t bytes = 0;
    uint64_t used = 0;
};

static uint64_t ncx_fnv64_parked(const std::vector<int>& toks, const std::vector<NcxImgSig>& imgs) {
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](const void* p, size_t n) {
        const uint8_t* b = (const uint8_t*)p;
        for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    };
    size_t n = std::min<size_t>(toks.size(), 4096);
    if (n > 0) mix(toks.data(), n * sizeof(int));
    uint64_t len = (uint64_t)toks.size();
    mix(&len, sizeof(len));
    for (const auto& im : imgs) mix(&im, sizeof(im));
    return h;
}

template <class T>
static bool ncx_w_pod(std::FILE* fp, const T& v) { return std::fwrite(&v, sizeof(T), 1, fp) == 1; }
template <class T>
static bool ncx_r_pod(std::FILE* fp, T& v) { return std::fread(&v, sizeof(T), 1, fp) == 1; }

template <class T>
static bool ncx_w_vec(std::FILE* fp, const std::vector<T>& v) {
    uint64_t n = (uint64_t)v.size();
    if (!ncx_w_pod(fp, n)) return false;
    return n == 0 || std::fwrite(v.data(), sizeof(T), n, fp) == n;
}
template <class T>
static bool ncx_r_vec(std::FILE* fp, std::vector<T>& v) {
    uint64_t n = 0;
    if (!ncx_r_pod(fp, n) || n > (16ull << 30)) return false;
    v.resize((size_t)n);
    return n == 0 || std::fread(v.data(), sizeof(T), n, fp) == n;
}

static bool ncx_ssd_write_file(const std::string& path, int kv_type, const NcxParkedConv& p) {
    const std::string tmp = path + ".tmp";
    std::FILE* fp = std::fopen(tmp.c_str(), "wb");
    if (!fp) return false;
    const char magic[8] = {'N','C','X','P','0','0','0','1'};
    bool ok = std::fwrite(magic, 1, 8, fp) == 8;
    ok = ok && ncx_w_pod(fp, kv_type);
    ok = ok && ncx_w_pod(fp, p.saved_len);
    ok = ok && ncx_w_pod(fp, p.mtp_mpos) && ncx_w_pod(fp, p.mtp_mpos_lo) && ncx_w_pod(fp, p.mtp_ring_max) && ncx_w_pod(fp, p.mtp_w);
    // Write lightweight metadata first so startup scan can skip payloads:
    uint64_t nck = (uint64_t)p.ckpts.size();
    ok = ok && ncx_w_pod(fp, nck);
    for (const auto& c : p.ckpts) {
        ok = ok && ncx_w_vec(fp, c.toks);
        ok = ok && ncx_w_vec(fp, c.imgs);
    }
    // Payloads:
    ok = ok && ncx_w_vec(fp, p.toks);
    ok = ok && ncx_w_vec(fp, p.imgs);
    for (const auto& c : p.ckpts) {
        ok = ok && ncx_w_pod(fp, c.mtp_ok);
        ok = ok && ncx_w_vec(fp, c.hprev);
        ok = ok && ncx_w_vec(fp, c.blob);
    }
    ok = ok && ncx_w_vec(fp, p.dsa_kv);
    ok = ok && ncx_w_vec(fp, p.mtp_ring);
    if (std::fflush(fp) != 0) ok = false;
    std::fclose(fp);
    if (!ok) { std::remove(tmp.c_str()); return false; }
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) { std::remove(tmp.c_str()); return false; }
    return true;
}

static bool ncx_ssd_read_header(const std::string& path, int expected_kv_type, NcxDiskEntry& out) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    char magic[8];
    if (std::fread(magic, 1, 8, fp) != 8 || std::memcmp(magic, "NCXP0001", 8) != 0) { std::fclose(fp); return false; }
    int kv_t = 0, slen = 0, mm = 0, mml = 0, mrm = 0, mw = 0;
    uint64_t nck = 0;
    bool ok = ncx_r_pod(fp, kv_t) && kv_t == expected_kv_type;
    ok = ok && ncx_r_pod(fp, slen) && ncx_r_pod(fp, mm) && ncx_r_pod(fp, mml) && ncx_r_pod(fp, mrm) && ncx_r_pod(fp, mw);
    ok = ok && ncx_r_pod(fp, nck) && nck <= 4096;
    if (!ok) { std::fclose(fp); return false; }
    out.path = path;
    out.ckpt_toks.resize((size_t)nck);
    out.ckpt_imgs.resize((size_t)nck);
    for (uint64_t i = 0; i < nck; ++i) {
        if (!ncx_r_vec(fp, out.ckpt_toks[i]) || !ncx_r_vec(fp, out.ckpt_imgs[i])) { std::fclose(fp); return false; }
    }
    std::fclose(fp);
    std::error_code ec;
    out.bytes = (uint64_t)fs::file_size(path, ec);
    return !ec;
}

static bool ncx_ssd_read_full(const std::string& path, int expected_kv_type, NcxParkedConv& p) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    char magic[8];
    if (std::fread(magic, 1, 8, fp) != 8 || std::memcmp(magic, "NCXP0001", 8) != 0) { std::fclose(fp); return false; }
    int kv_t = 0;
    uint64_t nck = 0;
    bool ok = ncx_r_pod(fp, kv_t) && kv_t == expected_kv_type;
    ok = ok && ncx_r_pod(fp, p.saved_len) && ncx_r_pod(fp, p.mtp_mpos) && ncx_r_pod(fp, p.mtp_mpos_lo) &&
              ncx_r_pod(fp, p.mtp_ring_max) && ncx_r_pod(fp, p.mtp_w) && ncx_r_pod(fp, nck) && nck <= 4096;
    if (!ok) { std::fclose(fp); return false; }
    p.ckpts.resize((size_t)nck);
    for (uint64_t i = 0; i < nck; ++i) {
        ok = ok && ncx_r_vec(fp, p.ckpts[i].toks) && ncx_r_vec(fp, p.ckpts[i].imgs);
    }
    ok = ok && ncx_r_vec(fp, p.toks) && ncx_r_vec(fp, p.imgs);
    for (uint64_t i = 0; i < nck && ok; ++i) {
        ok = ok && ncx_r_pod(fp, p.ckpts[i].mtp_ok) && ncx_r_vec(fp, p.ckpts[i].hprev) && ncx_r_vec(fp, p.ckpts[i].blob);
    }
    ok = ok && ncx_r_vec(fp, p.dsa_kv) && ncx_r_vec(fp, p.mtp_ring);
    std::fclose(fp);
    return ok;
}

static void ncx_ssd_enforce_quota(std::vector<NcxDiskEntry>& idx, uint64_t limit_bytes, const char* tag) {
    if (limit_bytes == 0) return;
    uint64_t tot = 0;
    for (const auto& e : idx) tot += e.bytes;
    while (tot > limit_bytes && !idx.empty()) {
        size_t v = 0;
        for (size_t i = 1; i < idx.size(); ++i) if (idx[i].used < idx[v].used) v = i;
        std::error_code ec;
        fs::remove(idx[v].path, ec);
        tot -= idx[v].bytes;
        std::fprintf(stderr, "[ncx] ssd-%s: LRU evicted %s (%.1f MiB)\n", tag, idx[v].path.c_str(), idx[v].bytes / 1048576.0);
        idx.erase(idx.begin() + (long)v);
    }
}

static void ncx_ssd_scan(const std::string& dir, int kv_type, std::vector<NcxDiskEntry>& idx, uint64_t& clock, const char* tag) {
    if (dir.empty()) return;
    std::error_code ec;
    fs::create_directories(dir, ec);
    uint64_t tot = 0;
    for (const auto& it : fs::directory_iterator(dir, ec)) {
        if (!it.is_regular_file()) continue;
        const std::string p = it.path().string();
        if (p.size() < 5 || p.substr(p.size() - 5) != ".ncxp") continue;
        NcxDiskEntry ent;
        if (ncx_ssd_read_header(p, kv_type, ent)) {
            ent.used = ++clock;
            tot += ent.bytes;
            idx.push_back(std::move(ent));
        }
    }
    std::fprintf(stderr, "[ncx] ssd-%s: scanned %s -> %zu entries (%.1f MiB)\n", tag, dir.c_str(), idx.size(), tot / 1048576.0);
}

static void ncx_ssd_spill(const std::string& dir, int kv_type, const NcxParkedConv& p, uint64_t limit_bytes,
                          std::vector<NcxDiskEntry>& idx, uint64_t& clock, const char* tag) {
    if (dir.empty() || p.toks.empty()) return;
    std::error_code ec;
    fs::create_directories(dir, ec);
    char fname[64];
    std::snprintf(fname, sizeof(fname), "%016llx.ncxp", (unsigned long long)ncx_fnv64_parked(p.toks, p.imgs));
    const std::string path = (fs::path(dir) / fname).string();
    const double t0 = now_s();
    if (!ncx_ssd_write_file(path, kv_type, p)) return;
    NcxDiskEntry ent;
    ent.path = path;
    ent.bytes = (uint64_t)fs::file_size(path, ec);
    ent.used = ++clock;
    for (const auto& c : p.ckpts) { ent.ckpt_toks.push_back(c.toks); ent.ckpt_imgs.push_back(c.imgs); }
    idx.erase(std::remove_if(idx.begin(), idx.end(), [&](const NcxDiskEntry& e) { return e.path == path; }), idx.end());
    idx.push_back(std::move(ent));
    std::fprintf(stderr, "[ncx] ssd-%s: spilled %d tokens (%.1f MiB) in %.1f ms -> %s\n",
                 tag, p.saved_len, fs::file_size(path, ec) / 1048576.0, (now_s() - t0) * 1000.0, fname);
    ncx_ssd_enforce_quota(idx, limit_bytes, tag);
}
