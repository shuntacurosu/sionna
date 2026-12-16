# Sionna

## 開発の流れ
0. 作業は worktree で行う（`main` の作業ツリーで直接作業しない）。
   - Claude は `EnterWorktree` を使う。手作業なら `git fetch origin` → `git worktree add --no-track -b <ブランチ> .claude/worktrees/<名前> origin/main`。
   - 作ったら worktree 内で `git submodule update --init` と `uv sync`（submodule と `.venv` は worktree ごとに別）。`ext/sionna-rt` は worktree 内で編集しない。
   - マージ後の片付け（Claude は `ExitWorktree` を keep で抜けてから）: `git -C <パス> status --porcelain --ignored` に残したいファイル（`.venv/` やキャッシュ以外）が無く、`git -C <パス> log HEAD --not --remotes` が空なのを確認 → `git worktree unlock <パス>`（ロック時）→ `git worktree remove --force <パス>`。
1. 実装したら、関係する単体テストを流す（`uv run pytest test/unit/<該当>`。worktree の `.venv` を使うため `uv run` を付ける）。
2. `/code-review xhigh` を実行する。
3. 指摘は、直すか、見送る理由を一行で残す（PR の説明文の「Review notes」節に書く）。
4. テストを流し直し、2〜3 を重大な指摘がなくなるまで繰り返す。
5. `/commit-commands:commit-push-pr` で PR を作る。

## 環境
- 環境構築は `skills/sionna-install` を参照する。
- torch と `triton-windows`（Windows の `torch.compile` 用）は組で上げる。`pyproject.toml` の `[tool.uv] constraint-dependencies` の torch の範囲（Windows/Linux）が `triton-windows` の範囲に対応している。始める前に `pyproject.toml` と `uv.lock` の変更はコミットしておく:
  1. torch の範囲を次の minor に上げて（例: `>=2.15,<2.16`）`uv lock --upgrade-package torch`。`uv.lock` の torch（cu130）が新しい minor になったか確認し、`name = "triton"` のバージョンを見る。
  2. `triton-windows` の範囲をその minor に合わせて（例: 3.8 → `>=3.8,<3.9`）`uv lock` → `uv sync`。
  3. torch が上がらなかった、またはその minor の `triton-windows` が PyPI に無いときは `git restore pyproject.toml uv.lock` → `uv sync` で戻す（範囲を緩めない）。
