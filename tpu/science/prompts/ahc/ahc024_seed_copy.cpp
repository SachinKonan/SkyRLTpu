#include <bits/stdc++.h>
using namespace std;
int main() {
    int n, m;
    cin >> n >> m;
    vector<vector<int>> c(n, vector<int>(n));
    for (auto& row : c) for (int& x : row) cin >> x;
    for (auto& row : c) for (int j = 0; j < n; j++) cout << row[j] << " \n"[j == n - 1];
}
