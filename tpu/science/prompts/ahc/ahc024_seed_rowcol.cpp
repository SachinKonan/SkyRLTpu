#include <bits/stdc++.h>
using namespace std;
const int N = 50, M = 100;
using Grid = array<array<int, N>, N>;
bitset<M + 1> adj0[M + 1];

void adjacency(const Grid& g, bitset<M + 1>* a) {
    for (int c = 0; c <= M; c++) a[c].reset();
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) {
        int c = g[i][j];
        if (i == 0 || j == 0 || i == N - 1 || j == N - 1) { a[c][0] = 1; a[0][c] = 1; }
        if (i + 1 < N) { int d = g[i + 1][j]; a[c][d] = 1; a[d][c] = 1; }
        if (j + 1 < N) { int d = g[i][j + 1]; a[c][d] = 1; a[d][c] = 1; }
    }
    for (int c = 0; c <= M; c++) a[c][c] = 0;
}

bool connected(const Grid& g) {
    static int seen[N][N]; memset(seen, 0, sizeof seen);
    vector<int> cnt(M + 1, 0), reached(M + 1, 0);
    for (auto& r : g) for (int c : r) cnt[c]++;
    deque<pair<int,int>> q;
    auto push = [&](int i, int j) { seen[i][j] = 1; reached[g[i][j]]++; q.push_back({i, j}); };
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++)   // color 0 starts from the border
        if (g[i][j] == 0 && (i == 0 || j == 0 || i == N - 1 || j == N - 1) && !seen[i][j]) push(i, j);
    vector<int> started(M + 1, 0);
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) {
        int c = g[i][j];
        if (c && !started[c]) { started[c] = 1; if (!seen[i][j]) push(i, j); }
        while (!q.empty()) {
            auto [x, y] = q.front(); q.pop_front();
            int dx[] = {1, -1, 0, 0}, dy[] = {0, 0, 1, -1};
            for (int k = 0; k < 4; k++) {
                int u = x + dx[k], v = y + dy[k];
                if (u < 0 || v < 0 || u >= N || v >= N || seen[u][v] || g[u][v] != g[x][y]) continue;
                push(u, v);
            }
        }
    }
    for (int c = 0; c <= M; c++) if (reached[c] != cnt[c]) return false;
    return true;
}

bool valid(const Grid& g) {
    static bitset<M + 1> a[M + 1]; adjacency(g, a);
    for (int c = 0; c <= M; c++) if (a[c] != adj0[c]) return false;
    return connected(g);
}

int main() {
    int n, m; cin >> n >> m; Grid g;
    for (auto& r : g) for (int& c : r) cin >> c;
    adjacency(g, adj0);
    for (bool improved = true; improved;) {
        improved = false;
        for (int i = 0; i < N; i++) {                       // delete row i, shift rows up
            Grid h = g;
            for (int r = i; r < N - 1; r++) h[r] = g[r + 1];
            h[N - 1].fill(0);
            if (h != g && valid(h)) { g = h; improved = true; }
        }
        for (int j = 0; j < N; j++) {                       // delete column j, shift left
            Grid h = g;
            for (int r = 0; r < N; r++) { for (int c = j; c < N - 1; c++) h[r][c] = g[r][c + 1]; h[r][N - 1] = 0; }
            if (h != g && valid(h)) { g = h; improved = true; }
        }
    }
    for (auto& r : g) { for (int j = 0; j < N; j++) cout << r[j] << " \n"[j == N - 1]; }
}
