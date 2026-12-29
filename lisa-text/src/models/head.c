// lisa-text: a target head's picks and samplers, the same for every model (models.h).
#include "models.h"

struct Head H;
void head_pick_rows(int T, int out, int row0, uint64_t children) {
    const uint64_t to = out == 3 ? H.picks : H.tok, pv = H.part, pi = H.part + (uint64_t)T * 16 * 4;
    const int after = out != 3;
    int greedy = 1;
    for (int s = 0; s < GSES; s++) greedy &= ((const float *)host(H.smp))[s * 8] <= 0;
    if (greedy) { // the pick sharded over the GPU, as Splash's greedy lanes
        RUN("pickg", 16, T, 256, .p = {H.lg, 0, H.smp, pv, pi}, .i = {H.nv, 0, row0, H.nv, model->eos, model->eot});
        RUN("pickr", T, 1, 32, .p = {0, to, H.smp, pv, pi}, .i = {H.nv, after, row0, H.nv});
    } else RUN("pick", T, 1, 1024, .p = {H.lg, to, H.smp, after ? 0 : children}, .i = {H.nv, after, row0, H.nv, model->eos, model->eot});
}
void head_sampler(int s, float temp, int top_k, float top_p, float min_p, uint64_t seed, int until) {
    const struct { float temp; int top_k; float top_p, min_p; uint32_t seed[2]; int until, zero; } p = {temp, top_k, top_p, min_p, {(uint32_t)seed, (uint32_t)(seed >> 32)}, until, 0};
    memcpy((char *)host(H.smp) + s * sizeof p, &p, sizeof p);
}
void head_pick(int s, int p, int row) {
    rows_seq(1, s, p - 1);
    RUN("pick", 1, 1, 1024, .p = {H.lg + (uint64_t)row * H.nv * 4, H.tok, H.smp}, .i = {H.nv, 1, 0, H.nv, model->eos, model->eot});
}
int *head_picks(void) { return host(H.picks); }
float *head_logits(int row) {
#ifdef __linux__ // out of the card's memory first
    const size_t bytes = (size_t)H.nv * 4;
    if (gpu_near(H.lg) && (H.copy || gpu_far(DROWS * bytes, &H.copy))) {
        float *to = (float *)H.copy + (size_t)row * H.nv;
        gpu_read(to, H.lg + (uint64_t)row * bytes, bytes);
        return to;
    }
#endif
    return (float *)host(H.lg) + (size_t)row * H.nv;
}
int *sess_tokens(int s) { return host(at_session(H.tok, s)); }
