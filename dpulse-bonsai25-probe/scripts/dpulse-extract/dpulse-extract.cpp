#include "llama.h"
#include "common.h"
#include "speculative-dpulse.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

static void bind_dpulse_params(const dpulse_gguf_model * m, llama_dpulse_params & dp) {
    const auto & hp = m->hparams;
    dp = {};
    dp.version               = hp.version;
    dp.target_layer_idx      = hp.target_layer_idx;
    dp.n_tap_layers          = hp.n_tap_layers;
    for (int32_t i = 0; i < 4; ++i) dp.tap_layers[i] = hp.tap_layers[i];
    dp.d_model               = hp.d_model;
    dp.d_fuse                = hp.d_fuse;
    dp.n_heads               = hp.n_heads;
    dp.n_kv_heads            = hp.n_kv_heads;
    dp.head_dim              = hp.head_dim;
    dp.n_rot                 = hp.n_rot;
    dp.target_rope_theta     = hp.target_rope_theta;
    dp.d_coarse              = hp.d_coarse;
    dp.coarse_heads          = hp.coarse_heads;
    dp.coarse_kv_heads       = hp.coarse_kv_heads;
    dp.coarse_head_dim       = hp.coarse_head_dim;
    dp.n_coarse_layers       = hp.n_coarse_layers;
    dp.chunk_size_enc        = hp.chunk_size_enc;
    dp.prefix_len            = hp.prefix_len;
    dp.local_win             = hp.local_win;
    dp.coarse_rope_theta     = hp.coarse_rope_theta;
    dp.max_draft_k           = hp.max_draft_k;
    dp.rms_norm_eps          = hp.rms_norm_eps;

    dp.fh_norm_0             = m->fh_norm_0;
    dp.fh_norm_1             = m->fh_norm_1;
    dp.fh_norm_h             = m->fh_norm_h;
    dp.fh_norm_res           = m->fh_norm_res;
    dp.fh_w0                 = m->fh_w0;
    dp.fh_w1                 = m->fh_w1;
    dp.fh_wh                 = m->fh_wh;
    dp.fh_up                 = m->fh_up;

    dp.eh_enorm              = m->eh_enorm;
    dp.eh_hnorm              = m->eh_hnorm;
    dp.eh_proj               = m->eh_proj;
    dp.eh_skip_e             = m->eh_skip_e;
    dp.eh_skip_h             = m->eh_skip_h;
    dp.eh_ff_norm            = m->eh_ff_norm;
    dp.eh_ff_gate            = m->eh_ff_gate;
    dp.eh_ff_up              = m->eh_ff_up;
    dp.eh_ff_gu              = m->eh_ff_gu;
    dp.eh_ff_down            = m->eh_ff_down;

    dp.eh_down_norm          = m->eh_down_norm;
    dp.eh_down               = m->eh_down;
    dp.chunker_proj          = m->chunker_proj;
    dp.chunker_norm          = m->chunker_norm;
    dp.coarse_init           = m->coarse_init;
    for (int32_t l = 0; l < hp.n_coarse_layers && l < 4; ++l) {
        const auto & src = m->coarse_layers[(size_t) l];
        auto & dst = dp.coarse_layers[l];
        dst.attn_norm = src.attn_norm;
        dst.wq        = src.wq;
        dst.wk        = src.wk;
        dst.wv        = src.wv;
        dst.wo        = src.wo;
        dst.q_norm    = src.q_norm;
        dst.k_norm    = src.k_norm;
        dst.ffn_norm  = src.ffn_norm;
        dst.w_gate    = src.w_gate;
        dst.w_up      = src.w_up;
        dst.w_down    = src.w_down;
    }
    dp.conv_in_norm          = m->conv_in_norm;
    dp.conv_proj             = m->conv_proj;
    dp.conv_out_norm         = m->conv_out_norm;
    dp.coarse_attn_bias_host = m->coarse_attn_bias_host.empty() ? nullptr : m->coarse_attn_bias_host.data();

    dp.lat_in_norm           = m->lat_in_norm;
    dp.lat_gate              = m->lat_gate;
    dp.lat_up                = m->lat_up;
    dp.lat_gu                = m->lat_gu;
    dp.lat_down              = m->lat_down;
    dp.lat_slot_emb          = m->lat_slot_emb;
    dp.eh_slot_bias          = m->eh_slot_bias;

    dp.lora_qkv_down         = m->lora_qkv_down;
    dp.lora_q_down           = m->lora_q_down;
    dp.lora_q_up             = m->lora_q_up;
    dp.lora_k_down           = m->lora_k_down;
    dp.lora_k_up             = m->lora_k_up;
    dp.lora_v_down           = m->lora_v_down;
    dp.lora_v_up             = m->lora_v_up;
    dp.lora_o_down           = m->lora_o_down;
    dp.lora_o_up             = m->lora_o_up;
    dp.lora_gate_down        = m->lora_gate_down;
    dp.lora_gate_up          = m->lora_gate_up;
    dp.lora_up_down          = m->lora_up_down;
    dp.lora_up_up            = m->lora_up_up;
    dp.lora_down_down        = m->lora_down_down;
    dp.lora_down_up          = m->lora_down_up;
    dp.lora_slot_gate_host   = m->lora_slot_gate_host.empty() ? nullptr : m->lora_slot_gate_host.data();

    dp.ffn_ad_gate           = m->ffn_ad_gate;
    dp.ffn_ad_up             = m->ffn_ad_up;
    dp.ffn_ad_gu             = m->ffn_ad_gu;
    dp.ffn_ad_down           = m->ffn_ad_down;

    dp.d2t                   = m->d2t;
    dp.d2t_host              = m->d2t_host.empty() ? nullptr : m->d2t_host.data();
    dp.d2t_size              = (int32_t) m->d2t_host.size();
}

static void convert_f32_to_f16(const float * src, std::vector<ggml_fp16_t> & dst, size_t n) {
    dst.resize(n);
    ggml_fp32_to_fp16_row(src, dst.data(), (int64_t) n);
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string dpulse_path;
    std::string corpus_path;
    std::string out_dir;
    std::string diag_tokens_path;
    int32_t diag_seq = 410;
    bool diag_decode = false;
    int32_t n_seq   = 430;
    int32_t seq_len = 512;
    int32_t topk    = 32;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--dpulse" && i + 1 < argc) dpulse_path = argv[++i];
        else if (a == "--corpus" && i + 1 < argc) corpus_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--n-seq" && i + 1 < argc) n_seq = std::atoi(argv[++i]);
        else if (a == "--seq-len" && i + 1 < argc) seq_len = std::atoi(argv[++i]);
        else if (a == "--topk" && i + 1 < argc) topk = std::atoi(argv[++i]);
        else if (a == "--diag-decode") diag_decode = true;
        else if (a == "--diag-tokens" && i + 1 < argc) diag_tokens_path = argv[++i];
        else if (a == "--diag-seq" && i + 1 < argc) diag_seq = std::atoi(argv[++i]);
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 1;
        }
    }

    if (diag_decode) {
        if (model_path.empty() || dpulse_path.empty() || diag_tokens_path.empty()) {
            std::fprintf(stderr, "Usage: dpulse-extract --diag-decode --model <gguf> --dpulse <gguf> --diag-tokens <tokens.i32> [--diag-seq 410]\n");
            return 1;
        }
        llama_backend_init();
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = 999;
        llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
        if (!model) return 1;
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);

        std::vector<int32_t> seq(512, 0);
        FILE * ft = std::fopen(diag_tokens_path.c_str(), "rb");
        if (!ft) return 1;
        std::fseek(ft, (long) diag_seq * 512L * (long) sizeof(int32_t), SEEK_SET);
        std::fread(seq.data(), sizeof(int32_t), 512, ft);
        std::fclose(ft);

        auto argmax_tok = [&](llama_context * ctx, int32_t idx) -> int32_t {
            const float * lg = llama_get_logits_ith(ctx, idx);
            int32_t best = 0; float bv = -1e30f;
            for (int32_t v = 0; v < n_vocab; ++v) if (lg[v] > bv) { bv = lg[v]; best = v; }
            return best;
        };

        auto run_mode = [&](const char * label, bool use_layer_dev, bool use_nextn_dev, bool incremental) {
            const bool use_dev = use_layer_dev || use_nextn_dev;
            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx = 1024;
            cparams.n_batch = 512;
            cparams.n_ubatch = 512;
            cparams.n_seq_max = 1;
            cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            llama_context * ctx = llama_init_from_model(model, cparams);
            ggml_backend_t bk = llama_dpulse_target_backend(ctx);
            std::string err;
            dpulse_gguf_model * dm = dpulse_gguf_load(dpulse_path, bk, &err);
            llama_dpulse_params dp;
            bind_dpulse_params(dm, dp);
            llama_set_embeddings_nextn(ctx, true, false);
            llama_set_embeddings_layer_inp(ctx, (uint32_t) dp.tap_layers[0], true);
            llama_set_embeddings_layer_inp(ctx, (uint32_t) dp.tap_layers[1], true);
            if (use_layer_dev) {
                llama_set_embeddings_layer_inp_dev(ctx, true);
            }
            if (use_nextn_dev) {
                llama_set_embeddings_nextn_dev(ctx, true);
            }
            llama_batch batch = llama_batch_init(512, 0, 1);

            if (!incremental) {
                // Mode A: single full prefill of 256 tokens, then check slot 0..3 at anchors 200..239
                llama_memory_clear(llama_get_memory(ctx), true);
                batch.n_tokens = 256;
                for (int32_t i = 0; i < 256; ++i) {
                    batch.token[i] = seq[i]; batch.pos[i] = i; batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0; batch.logits[i] = 1;
                }
                if (llama_decode(ctx, batch) != 0) { std::fprintf(stderr, "Mode A decode fail\n"); return; }
                std::vector<int32_t> tgt(256, 0);
                for (int32_t i = 0; i < 256; ++i) tgt[i] = argmax_tok(ctx, i);
                int hits[4] = {0,0,0,0}, tot = 0, s_acc = 0, s_dr = 0;
                for (int32_t a = 199; a < 205; ++a) {
                    llama_dpulse_reset(ctx, &dp, 0);
                    llama_dpulse_ingest(ctx, &dp, 0, 0, a + 1, seq.data());
                    int32_t out_t[4] = {0}, ng = llama_dpulse_draft(ctx, &dp, 0, seq[a + 1], 4, 0.0f, out_t, nullptr);
                    for (int j = 0; j < 4; ++j) if (j < ng && out_t[j] == tgt[a + 1 + j]) hits[j]++;
                    for (int j = 0; j < ng; ++j) { s_dr++; if (out_t[j] == tgt[a + 1 + j]) s_acc++; else break; }
                    if (a < 205) {
                        std::fprintf(stderr, "  [%s a=%d] draft=[%d,%d,%d,%d] tgt=[%d,%d,%d,%d]\n",
                                     label, a, out_t[0], out_t[1], out_t[2], out_t[3],
                                     tgt[a+1], tgt[a+2], tgt[a+3], tgt[a+4]);
                    }
                    tot++;
                }
                std::fprintf(stderr, "[%s] slot_acc=[%.1f,%.1f,%.1f,%.1f]%% | prefix_acc=%.1f%% (%d/%d) | mean_len=%.2f/4\n",
                             label, 100.0*hits[0]/tot, 100.0*hits[1]/tot, 100.0*hits[2]/tot, 100.0*hits[3]/tot,
                             100.0*s_acc/std::max(1,s_dr), s_acc, s_dr, (double)s_acc/tot);
            } else {
                // Compare MODE_A (a=199) directly against prefill + step
                // Compare MODE_B/C: prefill 0..199, then incremental greedy decode with speculative verify+commit
                llama_memory_clear(llama_get_memory(ctx), true);
                batch.n_tokens = 200;
                for (int32_t i = 0; i < 200; ++i) {
                    batch.token[i] = seq[i]; batch.pos[i] = i; batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0; batch.logits[i] = 1;
                }
                if (llama_decode(ctx, batch) != 0) { std::fprintf(stderr, "prefill fail\n"); return; }
                // Dump actual mean/absmax of h_nextn and layer_inp (host vs dev)
                if (use_dev) {
                    std::fprintf(stderr, "  [%s] dev_mode=1\n", label);
                }
                llama_dpulse_reset(ctx, &dp, 0);
                llama_dpulse_ingest(ctx, &dp, 0, 0, 200, seq.data());
                int32_t anchor = argmax_tok(ctx, 199);
                std::fprintf(stderr, "  [%s] seq[199]=%d seq[200]=%d pred(199)=%d\n", label, seq[199], seq[200], anchor);
                int32_t out_a[4] = {0}; float prob_a[4] = {0};
                llama_dpulse_draft(ctx, &dp, 0, seq[200], 4, 0.0f, out_a, prob_a);
                std::fprintf(stderr, "  [%s r=0 w/ seq[200]] draft=[%d,%d,%d,%d] probs=[%.3f,%.3f,%.3f,%.3f]\n",
                             label, out_a[0], out_a[1], out_a[2], out_a[3], prob_a[0], prob_a[1], prob_a[2], prob_a[3]);
                int32_t pos = 200;
                int32_t pending_n = 0;
                int32_t pending_toks[8] = {0};
                int32_t tot_acc = 0, tot_dr = 0, rounds = 0, slot0_hits = 0;
                while (pos < 280) {
                    int32_t out_t[4] = {0};
                    int32_t ng = llama_dpulse_step(ctx, &dp, 0, 0, pending_n, pending_n > 0 ? pending_toks : nullptr, anchor, 4, 0.0f, out_t, nullptr);
                    // Verify [anchor, out_t[0..ng-1]]
                    int32_t vn = 1 + ng;
                    batch.n_tokens = vn;
                    batch.token[0] = anchor; batch.pos[0] = pos; batch.n_seq_id[0] = 1; batch.seq_id[0][0] = 0; batch.logits[0] = 1;
                    pending_toks[0] = anchor;
                    for (int j = 0; j < ng; ++j) {
                        batch.token[1+j] = out_t[j]; batch.pos[1+j] = pos + 1 + j; batch.n_seq_id[1+j] = 1; batch.seq_id[1+j][0] = 0; batch.logits[1+j] = 1;
                        pending_toks[1+j] = out_t[j];
                    }
                    if (llama_decode(ctx, batch) != 0) { std::fprintf(stderr, "verify fail at pos=%d\n", pos); break; }
                    int32_t n_acc = 0;
                    int32_t next_tok = argmax_tok(ctx, 0);
                    int32_t tgt_show[4] = { next_tok, -1, -1, -1 };
                    for (int j = 0; j < ng; ++j) {
                        if (j > 0) tgt_show[j] = argmax_tok(ctx, j);
                        if (next_tok == out_t[j]) {
                            n_acc++;
                            next_tok = argmax_tok(ctx, j + 1);
                        } else {
                            break;
                        }
                    }
                    if (rounds < 6) {
                        std::fprintf(stderr, "  [%s r=%d pos=%d anc=%d] draft=[%d,%d,%d,%d] tgt0=%d n_acc=%d\n",
                                     label, rounds, pos, anchor, out_t[0], out_t[1], out_t[2], out_t[3], tgt_show[0], n_acc);
                    }
                    if (n_acc > 0) slot0_hits++;
                    tot_acc += n_acc;
                    tot_dr += ng;
                    rounds++;
                    // Remove rejected tail from target KV cache
                    llama_memory_seq_rm(llama_get_memory(ctx), 0, pos + 1 + n_acc, -1);
                    pending_n = 1 + n_acc;
                    pos += 1 + n_acc;
                    anchor = next_tok;
                }
                std::fprintf(stderr, "[%s] rounds=%d slot0=%.1f%% | total_acc=%.2f%% (%d/%d) | mean_acc_len=%.2f/4 | mean_tok/round=%.2f\n",
                             label, rounds, 100.0*slot0_hits/std::max(1,rounds), 100.0*tot_acc/std::max(1,tot_dr),
                             tot_acc, tot_dr, (double)tot_acc/std::max(1,rounds), (double)(tot_acc+rounds)/std::max(1,rounds));
            }
            llama_batch_free(batch);
            llama_dpulse_free(ctx);
            dpulse_gguf_free(dm);
            llama_free(ctx);
        };

        run_mode("MODE_A_HOST_PREFILL", false, false, false);
        run_mode("MODE_B_HOST_STEP",    false, false, true);
        run_mode("MODE_C1_LAYER_DEV",   true,  false, true);
        run_mode("MODE_C2_NEXTN_DEV",   false, true,  true);
        run_mode("MODE_C_BOTH_DEV",     true,  true,  true);

        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    if (model_path.empty() || dpulse_path.empty() || corpus_path.empty() || out_dir.empty()) {
        std::fprintf(stderr, "Usage: dpulse-extract --model <gguf> --dpulse <gguf> --corpus <txt> --out <dir> [--n-seq 430] [--seq-len 512] [--topk 32]\n");
        return 1;
    }

    fs::create_directories(out_dir);
    fs::create_directories(fs::path(out_dir) / "frozen");

    auto t_start = std::chrono::steady_clock::now();

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;

    std::fprintf(stderr, "[extract] Loading model: %s\n", model_path.c_str());
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "Failed to load model\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t n_embd  = llama_model_n_embd(model);
    std::fprintf(stderr, "[extract] n_vocab=%d, n_embd=%d, n_layer=%d\n",
                 n_vocab, n_embd, llama_model_n_layer(model));

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx       = (uint32_t) seq_len;
    cparams.n_batch     = (uint32_t) seq_len;
    cparams.n_ubatch    = (uint32_t) seq_len;
    cparams.n_seq_max   = 1;
    cparams.embeddings  = false;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "Failed to init context\n");
        return 1;
    }

    // Load DPulse GGUF on same GPU backend
    ggml_backend_t bk = llama_dpulse_target_backend(ctx);
    std::string err;
    dpulse_gguf_model * dm = dpulse_gguf_load(dpulse_path, bk, &err);
    if (!dm) {
        std::fprintf(stderr, "Failed to load DPulse '%s': %s\n", dpulse_path.c_str(), err.c_str());
        return 1;
    }
    llama_dpulse_params dp;
    bind_dpulse_params(dm, dp);
    const int32_t d2t_size = dp.d2t_size;
    std::fprintf(stderr, "[extract] Loaded DPulse v%d (d2t=%d, taps=[%d,%d], target_layer=%d)\n",
                 dp.version, d2t_size, dp.tap_layers[0], dp.tap_layers[1], dp.target_layer_idx);

    // Map full vocab tok -> d2t idx
    std::vector<int32_t> tok_to_d2t((size_t) n_vocab, -1);
    for (int32_t i = 0; i < d2t_size; ++i) {
        const int32_t t = dp.d2t_host[i];
        if (t >= 0 && t < n_vocab) tok_to_d2t[(size_t) t] = i;
    }

    // Read & tokenize corpus
    std::ifstream ifs(corpus_path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "Failed to open corpus '%s'\n", corpus_path.c_str());
        return 1;
    }
    std::stringstream ss;
    ss << ifs.rdbuf();
    std::string text = ss.str();

    std::vector<llama_token> all_toks(text.size() + 32);
    int32_t n_tok = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(),
                                   all_toks.data(), (int32_t) all_toks.size(), false, true);
    if (n_tok < 0) {
        all_toks.resize((size_t) (-n_tok) + 16);
        n_tok = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(),
                               all_toks.data(), (int32_t) all_toks.size(), false, true);
    }
    if (n_tok <= 0) {
        std::fprintf(stderr, "Tokenization failed\n");
        return 1;
    }
    all_toks.resize((size_t) n_tok);

    const int32_t max_avail_seq = n_tok / seq_len;
    if (n_seq > max_avail_seq) {
        std::fprintf(stderr, "[extract] Clamping n_seq from %d to %d (corpus has %d tokens)\n",
                     n_seq, max_avail_seq, n_tok);
        n_seq = max_avail_seq;
    }
    if (n_seq <= 0) {
        std::fprintf(stderr, "Corpus too short for even 1 sequence of %d tokens\n", seq_len);
        return 1;
    }

    // Collect unique tokens across selected sequences + parity dummy token 0
    std::set<int32_t> uniq_set;
    uniq_set.insert(0);
    for (int32_t s = 0; s < n_seq; ++s) {
        const size_t base = (size_t) s * (size_t) seq_len;
        for (int32_t i = 0; i < seq_len; ++i) {
            uniq_set.insert((int32_t) all_toks[base + i]);
        }
    }
    std::vector<int32_t> uniq_toks(uniq_set.begin(), uniq_set.end());
    std::fprintf(stderr, "[extract] Corpus tokens=%d, selected=%d seqs x %d (%d toks), unique=%zu\n",
                 n_tok, n_seq, seq_len, n_seq * seq_len, uniq_toks.size());

    // Dump frozen effective weights (with exact PTQ1_0 dequant + Hadamard pre-folded!)
    const std::string frozen_dir = (fs::path(out_dir) / "frozen").string();
    std::fprintf(stderr, "[extract] Dumping frozen weights to %s ...\n", frozen_dir.c_str());
    auto t_fw = std::chrono::steady_clock::now();
    if (!llama_dpulse_dump_frozen_weights(ctx, dp.d2t_host, d2t_size,
                                          uniq_toks.data(), (int32_t) uniq_toks.size(),
                                          frozen_dir.c_str())) {
        std::fprintf(stderr, "Failed to dump frozen weights\n");
        return 1;
    }
    double fw_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_fw).count();
    std::fprintf(stderr, "[extract] Frozen weights dumped in %.1fs\n", fw_sec);

    // Enable host extraction for nextn + tap layers [16, 40]
    llama_set_embeddings_nextn(ctx, true, false);
    llama_set_embeddings_layer_inp(ctx, (uint32_t) dp.tap_layers[0], true);
    llama_set_embeddings_layer_inp(ctx, (uint32_t) dp.tap_layers[1], true);

    // Open streaming cache files
    auto open_wb = [&](const std::string & name) -> FILE * {
        std::string p = (fs::path(out_dir) / name).string();
        FILE * f = std::fopen(p.c_str(), "wb");
        if (!f) std::fprintf(stderr, "Failed to open %s\n", p.c_str());
        return f;
    };
    FILE * f_toks   = open_wb("tokens.i32");
    FILE * f_tap16  = open_wb("h_tap16.f16");
    FILE * f_tap40  = open_wb("h_tap40.f16");
    FILE * f_nextn  = open_wb("h_nextn.f16");
    FILE * f_topk_i = open_wb("topk_idx.i32");
    FILE * f_topk_p = open_wb("topk_logp.f16");
    FILE * f_top1   = open_wb("top1_d2t.i32");
    if (!f_toks || !f_tap16 || !f_tap40 || !f_nextn || !f_topk_i || !f_topk_p || !f_top1) {
        return 1;
    }

    // Write metadata json
    {
        std::ofstream mf(fs::path(out_dir) / "meta.json");
        mf << "{\n"
           << "  \"n_seq\": " << n_seq << ",\n"
           << "  \"seq_len\": " << seq_len << ",\n"
           << "  \"n_embd\": " << n_embd << ",\n"
           << "  \"d2t_size\": " << d2t_size << ",\n"
           << "  \"topk\": " << topk << ",\n"
           << "  \"n_vocab\": " << n_vocab << ",\n"
           << "  \"tap0\": " << dp.tap_layers[0] << ",\n"
           << "  \"tap1\": " << dp.tap_layers[1] << ",\n"
           << "  \"n_unique_toks\": " << uniq_toks.size() << "\n"
           << "}\n";
    }

    llama_batch batch = llama_batch_init(seq_len, 0, 1);
    std::vector<ggml_fp16_t> f16_buf;
    std::vector<int32_t> topk_idx_seq((size_t) seq_len * (size_t) topk);
    std::vector<float>   topk_lp_f32((size_t) seq_len * (size_t) topk);
    std::vector<ggml_fp16_t> topk_lp_f16;
    std::vector<int32_t> top1_seq((size_t) seq_len);
    std::vector<std::pair<float, int32_t>> cand((size_t) d2t_size);

    bool parity_done = false;
    auto t_loop = std::chrono::steady_clock::now();

    for (int32_t s = 0; s < n_seq; ++s) {
        llama_memory_clear(llama_get_memory(ctx), true);
        const llama_token * seq_toks = all_toks.data() + (size_t) s * (size_t) seq_len;

        batch.n_tokens = seq_len;
        for (int32_t i = 0; i < seq_len; ++i) {
            batch.token[i]     = seq_toks[i];
            batch.pos[i]       = i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = 1;
        }

        if (llama_decode(ctx, batch) != 0) {
            std::fprintf(stderr, "llama_decode failed at seq %d\n", s);
            return 1;
        }

        const float * h_nextn = llama_get_embeddings_nextn(ctx);
        const float * h_tap0  = llama_get_embeddings_layer_inp(ctx, (uint32_t) dp.tap_layers[0]);
        const float * h_tap1  = llama_get_embeddings_layer_inp(ctx, (uint32_t) dp.tap_layers[1]);
        if (!h_nextn || !h_tap0 || !h_tap1) {
            std::fprintf(stderr, "Null hidden state pointer at seq %d (nextn=%p tap0=%p tap1=%p)\n",
                         s, (const void*)h_nextn, (const void*)h_tap0, (const void*)h_tap1);
            return 1;
        }

        // Write parity test reference from sequence 0 using real C++ llama_dpulse_step
        if (!parity_done) {
            parity_done = true;
            const int32_t anchors[] = { 64, 128, 256, 384 };
            FILE * fp = open_wb("parity_ref.bin");
            int32_t n_anc = 4;
            std::fwrite(&n_anc, sizeof(int32_t), 1, fp);
            for (int32_t a : anchors) {
                llama_dpulse_reset(ctx, &dp, 0);
                llama_dpulse_ingest(ctx, &dp, 0, 0, a + 1, seq_toks);
                int32_t out_t[4] = {0,0,0,0};
                float   out_p[4] = {0,0,0,0};
                int32_t n_got = llama_dpulse_draft(ctx, &dp, 0, seq_toks[a + 1], 4, 0.0f, out_t, out_p);
                std::fwrite(&a, sizeof(int32_t), 1, fp);
                std::fwrite(&n_got, sizeof(int32_t), 1, fp);
                std::fwrite(out_t, sizeof(int32_t), 4, fp);
                std::fwrite(out_p, sizeof(float), 4, fp);
                std::fprintf(stderr, "[parity] anchor=%d n_got=%d toks=[%d,%d,%d,%d] probs=[%.4f,%.4f,%.4f,%.4f]\n",
                             a, n_got, out_t[0], out_t[1], out_t[2], out_t[3],
                             out_p[0], out_p[1], out_p[2], out_p[3]);
            }
            std::fclose(fp);
        }

        std::fwrite(seq_toks, sizeof(int32_t), (size_t) seq_len, f_toks);
        const size_t h_elems = (size_t) seq_len * (size_t) n_embd;
        convert_f32_to_f16(h_tap0,  f16_buf, h_elems); std::fwrite(f16_buf.data(), sizeof(ggml_fp16_t), h_elems, f_tap16);
        convert_f32_to_f16(h_tap1,  f16_buf, h_elems); std::fwrite(f16_buf.data(), sizeof(ggml_fp16_t), h_elems, f_tap40);
        convert_f32_to_f16(h_nextn, f16_buf, h_elems); std::fwrite(f16_buf.data(), sizeof(ggml_fp16_t), h_elems, f_nextn);

        // Extract top-K teacher log-probs in d2t subspace (normalized against FULL vocab logsumexp)
        for (int32_t i = 0; i < seq_len; ++i) {
            const float * lg = llama_get_logits_ith(ctx, i);
            float max_v = -std::numeric_limits<float>::infinity();
            int32_t argmax_full = 0;
            for (int32_t v = 0; v < n_vocab; ++v) {
                if (lg[v] > max_v) { max_v = lg[v]; argmax_full = v; }
            }
            double sum_exp = 0.0;
            for (int32_t v = 0; v < n_vocab; ++v) {
                sum_exp += std::exp((double) (lg[v] - max_v));
            }
            const float lse = max_v + (float) std::log(sum_exp);
            top1_seq[i] = tok_to_d2t[(size_t) argmax_full];

            for (int32_t d = 0; d < d2t_size; ++d) {
                cand[d] = { lg[dp.d2t_host[d]], d };
            }
            std::partial_sort(cand.begin(), cand.begin() + topk, cand.end(),
                              [](const auto & a, const auto & b) { return a.first > b.first; });
            const size_t off = (size_t) i * (size_t) topk;
            for (int32_t k = 0; k < topk; ++k) {
                topk_idx_seq[off + k] = cand[k].second;
                topk_lp_f32[off + k]  = cand[k].first - lse;
            }
        }
        std::fwrite(topk_idx_seq.data(), sizeof(int32_t), topk_idx_seq.size(), f_topk_i);
        convert_f32_to_f16(topk_lp_f32.data(), topk_lp_f16, topk_lp_f32.size());
        std::fwrite(topk_lp_f16.data(), sizeof(ggml_fp16_t), topk_lp_f16.size(), f_topk_p);
        std::fwrite(top1_seq.data(), sizeof(int32_t), top1_seq.size(), f_top1);

        if ((s + 1) % 25 == 0 || s + 1 == n_seq) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_loop).count();
            double toks_done = (double) (s + 1) * seq_len;
            double eta = dt * (n_seq - (s + 1)) / (s + 1);
            std::fprintf(stderr, "[extract] seq %d/%d (%.0f tok/s, elapsed %.1fs, ETA %.1fs)\n",
                         s + 1, n_seq, toks_done / dt, dt, eta);
        }
    }

    std::fclose(f_toks);
    std::fclose(f_tap16);
    std::fclose(f_tap40);
    std::fclose(f_nextn);
    std::fclose(f_topk_i);
    std::fclose(f_topk_p);
    std::fclose(f_top1);

    llama_batch_free(batch);
    llama_dpulse_free(ctx);
    dpulse_gguf_free(dm);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::fprintf(stderr, "[extract] DONE in %.1fs\n", total);
    return 0;
}
