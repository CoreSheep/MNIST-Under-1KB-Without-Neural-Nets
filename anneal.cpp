// Training only. Solve a local quadratic surrogate by sampling one byte at a time.
// The state is indexed into the table of printable characters. Each row has ten
// class weights. H and linear specify the cost of changing the initial weights.
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

constexpr int D = 10;
extern "C" void solve(int n, int m, int runs, int sweeps, int seed, float heat,
                      const float *table, const float *H, const float *linear,
                      const int *init, int *results, float *costs) {
    int width = n * D;
    std::mt19937 rand(seed);
    std::vector<int> order(n), state(n);
    std::vector<float> g(width), e(m), diag(n * m), wt(m * D);
    for (int a = 0; a < D; a++)
        for (int j = 0; j < m; j++)
            wt[a * m + j] = table[j * D + a];
    for (int i = 0; i < n; i++) {
        order[i] = i;
        for (int j = 0; j < m; j++) {
            const float *v = table + j * D;
            for (int a = 0; a < D; a++)
                for (int b = 0; b < D; b++)
                    diag[i * m + j] += .5f * v[a] * H[(i * D + a) * width + i * D + b] * v[b];
        }
    }
    for (int r = 0; r < runs; r++) {
        std::copy(init, init + n, state.begin());
        std::copy(linear, linear + width, g.begin());
        float cur = 0, best = 0;
        int *out = results + r * n;
        std::copy(init, init + n, out);
        for (int s = 0; s < sweeps; s++) {
            float t = heat * std::exp(-5.f * s / (sweeps - 1));
            std::shuffle(order.begin(), order.end(), rand);
            for (int i : order) {
                const float *h = H + i * D * width;
                const float *u = table + state[i] * D;
                std::copy(diag.data() + i * m, diag.data() + (i + 1) * m, e.begin());
                for (int a = 0; a < D; a++) {
                    float coeff = g[i * D + a];
                    for (int b = 0; b < D; b++)
                        coeff -= h[a * width + i * D + b] * u[b];
                    for (int j = 0; j < m; j++)
                        e[j] += wt[a * m + j] * coeff;
                }
                int choice = state[i];
                float min = e[choice];
                for (int j = 0; j < m; j++)
                    if (e[j] < min) {
                        min = e[j];
                        choice = j;
                    }
                if (s + 2 < sweeps) {
                    float total = 0;
                    for (int j = 0; j < m; j++)
                        if (e[j] < min + t * 12) {
                            float w = std::exp((min - e[j]) / t);
                            total += w;
                            if (std::generate_canonical<float, 24>(rand) * total < w)
                                choice = j;
                        }
                }
                if (choice == state[i])
                    continue;
                cur += e[choice] - e[state[i]];
                state[i] = choice;
                for (int a = 0; a < D; a++) {
                    const float *row = h + a * width;
                    float d = table[choice * D + a] - u[a];
                    for (int k = 0; k < width; k++)
                        g[k] += d * row[k];
                }
                if (cur < best) {
                    best = cur;
                    std::copy(state.begin(), state.end(), out);
                }
            }
        }
        costs[r] = best;
    }
}

// Refine by measuring a clipped margin loss directly on a batch of images.
// Scores for the true class are shifted out of the max over competing digits.
// For unit length features and bounded weights 100 exceeds any possible gap.
extern "C" double refine(int n, int m, int count, int steps, int seed, float temp,
                         float margin, float penalty, const float *table, const float *x,
                         const int *y, int *indices) {
    std::mt19937 gen(seed);
    std::vector<int> state(indices, indices + n);
    std::vector<float> scores(count * 10, 0), offset(count * 10, 0), dif(count), temp1(count);
    for (int j = 0; j < count; j++) {
        for (int i = 0; i < n; i++)
            for (int k = 0; k < 10; k++)
                scores[k * count + j] += x[i * count + j] * table[10 * state[i] + k];
        offset[y[j] * count + j] = -100.f;
        for (int k = 0; k < 10; k++)
            scores[k * count + j] += offset[k * count + j];
    }
    auto loss = [&](const float *z, const float *u) {
        for (int j = 0; j < count; j++) {
            int k = y[j];
            dif[j] = (scores[k * count + j] + 100) + z[j] * u[k];
            temp1[j] = -1e8;
        }
        for (int k = 0; k < 10; k++) {
            const float *s = scores.data() + k * count;
            for (int j = 0; j < count; j++)
                temp1[j] = std::max(temp1[j], s[j] + z[j] * u[k]);
        }
        float total = 0;
        for (int j = 0; j < count; j++) {
            float r = temp1[j] - dif[j];
            total += std::min(1.0f, std::max(0.f, .5f + .5f * r / margin)) +
                     penalty * std::max(r, 0.f);
        }
        return total / count;
    };
    float delta[10] = {};
    float best = loss(x, delta), current = best;
    for (int step = 0; step < steps; step++) {
        int i = gen() % n, id = gen() % m;
        if (id == state[i])
            continue;
        for (int k = 0; k < 10; k++)
            delta[k] = table[10 * id + k] - table[10 * state[i] + k];
        const float *z = x + i * count;
        float cost = loss(z, delta);
        float tempStep = temp * std::exp(-3.f * step / steps);
        if (cost < current ||
            (cost - current < tempStep * 14 && std::generate_canonical<float, 24>(gen) <
                                                   std::exp((current - cost) / tempStep))) {
            state[i] = id;
            for (int k = 0; k < 10; k++)
                for (int j = 0; j < count; j++)
                    scores[k * count + j] += z[j] * delta[k];
            current = cost;
            if (cost < best) {
                best = cost;
                std::copy(state.begin(), state.end(), indices);
            }
        }
    }
    return best;
}
