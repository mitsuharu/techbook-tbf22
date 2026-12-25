---
class: content
title: 第 4 章 Swift 製推論エンジン amatsubame の中身
author: Mitsuharu Emoto
profile: |
  普段はモバイルアプリ開発などを中心に Swift を書いています。ローカル LLM 推論の仕組みを理解するため、Swift 製の推論エンジン amatsubame を開発しています。
---

<div class="doc-header">
  <div class="doc-title">第 4 章 Swift 製推論エンジン amatsubame の中身</div>
  <div class="doc-author">Mitsuharu Emoto</div>
</div>

# 第 4 章 Swift 製推論エンジン amatsubame の中身

ここからは、私が Swift 6.x で一から設計・開発しているローカル LLM 推論エンジン`amatsubame`の実装を見ていきます。

既存の推論エンジン（`llama.cpp`など）の C++ ラッパーにはせず、データ構造や数式、メモリ配置、GPU カーネルの意図を Swift コードから追える形を目指しています。最初のターゲットモデルは`Qwen4-35B-A3B`です。64 GB RAM と 12 GB VRAM（RTX 4070）クラスのコンシューマ PC で実用速度を出すことを目標に開発を進めています。対応 OS は Linux（Ubuntu）と Windows が主対象で、macOS は現時点で CPU バックエンドのみ実験的に動作します。

## モジュール構成

`amatsubame`は外部ライブラリに依存せず、Swift Package Manager（SwiftPM）のモジュールとして役割ごとに分割しています。

```mermaid
flowchart TD
    CLI["amatsubame CLI / AmatsubameServer"] --> MODEL["AmatsubameModel\n(Qwen4Model, Cache, Sampler)"]
    CLI --> TOK["AmatsubameTokenizer\n(BPE, ChatEncoder)"]
    MODEL --> BACK["AmatsubameBackend\n(ComputeBackend, OffloadManager)"]
    MODEL --> WGT["AmatsubameWeights\n(WeightStore, GGUF, Safetensors)"]
    BACK --> CPU["AmatsubameCPU\n(CPUBackend + CAmatsubameSIMD)"]
    BACK --> VK["AmatsubameVulkan\n(VulkanBackend + CVulkan)"]
    MODEL --> CORE["AmatsubameCore\n(TensorShape, DType, QuantFormat)"]
    WGT --> CORE
    BACK --> CORE
```

主なモジュールの役割は次のとおりです。

| モジュール | 役割 |
| :-- | :-- |
| `AmatsubameCore` | テンソル形状（`TensorShape`）、データ型（`DType`）、量子化形式、モデル設定などの基礎型 |
| `AmatsubameWeights` | Safetensors や GGUF v3 ファイルを`mmap`で読み込み、`WeightStore`経由で統一的に提供 |
| `AmatsubameTokenizer` | BPE による文字列とトークン ID 列の相互変換、チャットテンプレートの組み立て |
| `AmatsubameBackend` | 演算プロトコル`ComputeBackend`と、VRAM/RAM/SSD の 3 階層オフロード管理（`OffloadManager`） |
| `AmatsubameCPU` / `Vulkan` | `ComputeBackend`の具体的な実装（CPU 参照実装＋AVX2 SIMD、および Vulkan Compute） |
| `AmatsubameModel` | 推論グラフ（`Qwen4Model`）、推論状態キャッシュ（`Qwen4Cache`）、サンプラー（`TokenSampler`） |
| `AmatsubameServer` | OpenAI 互換 API（`/v1/chat/completions`や`/v1/responses`）とブラウザ UI（Studio） |

## `ComputeBackend`による演算の抽象化

`amatsubame`の設計で軸になっているのが、推論グラフ（`AmatsubameModel`）を`ComputeBackend`プロトコルだけに依存させている点です。

`Sources/AmatsubameBackend/ComputeBackend.swift`には第 2 章で作った関数とよく似たメソッドが並んでいます。

```swift
public protocol ComputeBackend: Sendable {
  func allocate(bytes: Int, usage: BufferUsage) throws -> DeviceBuffer
  func release(_ buffer: DeviceBuffer)
  func upload(_ data: UnsafeRawBufferPointer, to buffer: DeviceBuffer, offset: Int) throws
  func download(
    from buffer: DeviceBuffer,
    offset: Int,
    into dest: UnsafeMutableRawBufferPointer
  ) throws

  func rmsNorm(
    input: TensorView,
    weight: TensorView,
    eps: Float,
    weightOffset: Float,
    groupSize: Int?,
    output: TensorView
  ) throws

  func linear(
    input: TensorView,
    weight: MatrixWeightView,
    output: TensorView
  ) throws

  func silu(input: TensorView, output: TensorView) throws
  func sigmoid(input: TensorView, output: TensorView) throws
  func siluMul(gate: TensorView, up: TensorView, output: TensorView) throws
  func softmax(input: TensorView, output: TensorView) throws
  // 以下、Attention や Conv1D などのプリミティブが続く
}
```

第 2 章の単純な関数との違いは入出力に Swift の配列`[Float]`の代わりに`TensorView`を使う点です。`TensorView`は、どの`DeviceBuffer`のどのオフセットに、どんな形状・データ型で置かれているかを表します。これにより、`CPUBackend`と`VulkanBackend`のどちらでも同じ`Qwen4Model`のコードで推論できます。将来の`MetalBackend`対応もこのプロトコルを実装するだけで差し替えられる見通しです。

## `WeightStore`によるモデル読み込みの吸収

LLM の重みファイルには公式配布の Safetensors 形式や、量子化済み配布で広く使われている GGUF v3 形式などがあります。しかも GGUF ファイルではテンソル名や次元の並び順（内側優先）が公式 Safetensors と異なります。

`amatsubame`では、こうしたフォーマットの差異を`WeightStore`プロトコル（`SafetensorsWeightStore`と`GGUFWeightStore`）の内側に閉じ込めています。また、`MappedFile`による`mmap`を使い、ファイル全体をメモリへコピーせずに OS のページキャッシュ経由で必要な部分だけを読み込みます。

特に量子化済みの`embed_tokens`（トークン埋め込みテーブル）は、248,320 語彙 × 2,048 次元とサイズが大きくなります。そこで`TokenEmbeddingTable.hostQuantized`としてホストの`mmap`に置いたまま、必要なトークン ID の 1 行だけをオンザフライで展開し、VRAM 消費を抑えています。

## `Qwen4DecoderLayer`と 1 トークン生成の流れ

`Qwen4-35B-A3B`は、第 3 章で紹介した一般的な Transformer の骨格をベースにしつつ、いくつかの最新構造を組み合わせています。`Sources/AmatsubameModel/Qwen4Model.swift`の`Qwen4DecoderLayer`を見ると、1 層の構成がそのまま読み取れます。

```swift
public struct Qwen4DecoderLayer: Sendable {
  public let backend: any ComputeBackend
  fileprivate let secondary: (any ComputeBackend)?
  public let layerIndex: Int
  public let ple: Qwen4PLELayer?
  public let attnHyperConnection: HyperConnection
  public let attention: Qwen4AttentionBlock
  public let mlpHyperConnection: HyperConnection
  public let mlp: Qwen4SparseMoE
}
```

全 40 層（`hidden_size = 2048`）の中で、各コンポーネントは次の役割をもっています。

```mermaid
flowchart TD
    IN["input_ids"] --> EMB["embed_tokens"]
    EMB --> EXP["4 ストリーム展開 (Hyper-Connections)"]
    EXP --> LOOP["40 層のデコーダ処理"]
    LOOP --> MIX["ストリーム集約"]
    MIX --> HEAD["lm_head (248,320 語彙)"]
    HEAD --> SAMP["TokenSampler (次の 1 トークン)"]
```

1. Hyper-Connections：残差接続を 4 本の並列ストリーム（幅`4 * 2048 = 8192`）へ拡張し、Attention 前後や MLP 前後で情報を混ぜ合わせる
2. Hybrid Attention：40 層を 3:1 で構成する。30 層は固定状態（合計 60 MB）の`GatedDeltaNet`、残り 10 層は GQA 16:2 と長文向けスパース選択を備えた`Qwen4SparseAttention`である
3. MoE（`Qwen4SparseMoE`）：全 40 層に 256 個のルーティング対象エキスパートと 1 個の共有エキスパートをもち、1 トークンごとに上位 8 個（Top-8）を選んで計算する
4. Engram/PLE（`Qwen4PLELayer`）：Layer 1 にだけ置かれた巨大な知識テーブル（約 20.5B パラメータ、Q4 相当で約 11.52 GB）である。直近トークンの 2-gram/3-gram ハッシュで 16 行だけを引いて層に注入する

これらの推論状態は`Qwen4Cache`が 3 種類まとめて管理します。10 層分の KV キャッシュ、30 層分の GatedDeltaNet 状態、Layer 1 の PLE 用トークン履歴です。

## サンプリングと PyTorch との数値一致の検証

40 層を抜けて`lm_head`から出力された 248,320 次元のロジットは`TokenSampler`（`Sources/AmatsubameModel/Sampler.swift`）へ渡されます。`SamplingParameters`では`temperature`、`topK`、`topP`、`minP`、`seed`を指定可能です。`temperature == 0`または`topK == 1`なら決定論的な`argmax`（Greedy）を返します。乱数生成器にも OS に依存しない`SplitMix64`（`SeededGenerator`）を採用し、同じシードなら常に同じ出力が再現できるようにしました。

また、推論エンジンを自作するときに怖いのは「それっぽい文章は出るけれど、途中の計算が微妙に間違っている」状態です。`amatsubame`では PyTorch で縮小モデル（Tiny Qwen4）を動かした正解データ（`golden.safetensors`）を用意しました。これを`Qwen4EndToEndTests`で毎回テストしています。

- 一括 Prefill の出力ロジットが PyTorch の正解と絶対誤差`1e-4`未満、コサイン類似度`0.99999`以上、次トークンの`argmax`完全一致であること
- 前半 4 トークンを Prefill し、後半 4 トークンを 1 トークンずつ Decode した結果が、8 トークン一括 Prefill と一致すること

こうして「まず正確に動くこと」をテストにより固めたうえで、次の第 5 章の高速化へ進みました。
