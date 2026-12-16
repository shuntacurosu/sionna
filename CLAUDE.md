# Sionna

## 開発の流れ
1. 実装したら、関係する単体テストを流す（`pytest test/unit/<該当>`）。
2. `/code-review xhigh` を実行する。
3. 指摘は、直すか、見送る理由を一行で残す（PR の説明文の「Review notes」節に書く）。
4. テストを流し直し、2〜3 を重大な指摘がなくなるまで繰り返す。
5. `/commit-commands:commit-push-pr` で PR を作る。

## 環境
- 環境構築は `skills/sionna-install` を参照する。
