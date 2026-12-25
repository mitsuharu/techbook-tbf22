---
class: content
title: 第 2 章 Swift で 3 層ニューラルネットの推論を書く
author: Mitsuharu Emoto
profile: |
  普段はモバイルアプリ開発などを中心に Swift を書いています。ローカル LLM 推論の仕組みを理解するため、Swift 製の推論エンジン amatsubame を開発しています。
---

<div class="doc-header">
  <div class="doc-title">第 2 章 Swift で 3 層ニューラルネットの推論を書く</div>
  <div class="doc-author">Mitsuharu Emoto</div>
</div>

# 第 2 章 Swift で 3 層ニューラルネットの推論を書く

第 1 章では 3 層ニューラルネットワークの推論が線形変換、活性化関数、Softmax の 3 つの計算で成り立つことを確認しました。この章ではその計算を外部ライブラリを使わず、標準の Swift だけで実装してみます。

コードの書き方は`amatsubame`の参照実装である`CPUBackend`と同じ考え方にそろえます。ここで作った小さな部品がそのまま第 4 章以降の推論エンジンの理解につながります。

## 行列を 1 次元配列でもつ理由

Swift で行列を表現しようとすると、最初は`[[Float]]`のような 2 次元配列を使いたくなります。しかし、推論エンジンでは通常、1 次元配列`[Float]`と「行数・列数」のメタデータをセットにして扱います。

理由は主に 2 つあります。

1. メモリ上にデータが連続して並ぶため、CPU のキャッシュを活用しやすく、ポインタ経由の高速な読み書きや GPU 転送もしやすい
2. 行列だけでなく 3 次元・4 次元の配列（テンソル）も同じ 1 次元バッファと形状情報（`shape`）で統一して扱える

`outFeatures`行`inFeatures`列の行列を 1 次元配列に並べる場合、行優先（Row-major）と呼ばれる方式を使います。`row`行目の`col`列目の要素はインデックス`row * inFeatures + col`に配置します。

```swift
import Foundation

struct LinearLayer {
    let inFeatures: Int
    let outFeatures: Int
    /// 長さ outFeatures * inFeatures の 1 次元配列（Row-major）
    let weight: [Float]
    /// 長さ outFeatures のバイアス（不要な層では nil にできる）
    let bias: [Float]?
}
```

`amatsubame`でも、`TensorShape`とバイト配列（`DeviceBuffer`）を分ける同じ構造を採用しています。

## 3 つの基本演算を Swift で実装する

第 1 章の数式を、そのまま Swift の関数として書きます。

### 線形変換（`linear`）

入力ベクトル`x`（長さ`inFeatures`）と重み行列`weight`（`outFeatures x inFeatures`）から、出力ベクトル`y`（長さ`outFeatures`）を計算します。

```swift
func linear(input x: [Float], layer: LinearLayer) -> [Float] {
    precondition(x.count == layer.inFeatures, "入力次元が一致しません")
    precondition(layer.weight.count == layer.outFeatures * layer.inFeatures, "重みサイズが一致しません")

    var y = [Float](repeating: 0, count: layer.outFeatures)
    for o in 0..<layer.outFeatures {
        let rowOffset = o * layer.inFeatures
        var acc: Float = layer.bias?[o] ?? 0
        for k in 0..<layer.inFeatures {
            acc += x[k] * layer.weight[rowOffset + k]
        }
        y[o] = acc
    }
    return y
}
```

外側のループが出力の各要素`o`、内側のループが入力の次元`k`です。第 1 章で手計算した内積そのものが、`acc += x[k] * layer.weight[rowOffset + k]`の 1 行に対応しています。

### 活性化関数（`silu`）

要素ごとに`v / (1.0 + expf(-v))`を計算します。

```swift
func silu(_ x: [Float]) -> [Float] {
    var out = [Float](repeating: 0, count: x.count)
    for i in 0..<x.count {
        let v = x[i]
        out[i] = v / (1.0 + expf(-v))
    }
    return out
}
```

実は`amatsubame`の`Sources/AmatsubameCPU/CPUBackend.swift`にある`silu`の実装も、ほとんど同じループで書かれています。

### 確率への変換（`softmax`）

オーバーフローを防ぐため、まず配列の最大値`maxVal`を求めてから指数関数を計算します。

```swift
func softmax(_ logits: [Float]) -> [Float] {
    guard let maxVal = logits.max() else { return [] }

    var exps = [Float](repeating: 0, count: logits.count)
    var sumExp: Float = 0
    for i in 0..<logits.count {
        let e = expf(logits[i] - maxVal)
        exps[i] = e
        sumExp += e
    }

    var probs = [Float](repeating: 0, count: logits.count)
    for i in 0..<logits.count {
        probs[i] = exps[i] / sumExp
    }
    return probs
}
```

## 3 層ニューラルネットワークを組み立てて動かす

ここまで作った部品を組み合わせて、入力 3 次元 → 隠れ層 4 次元 → 出力 2 次元のネットワークを定義します。

```swift
struct SimpleMLP {
    let hiddenLayer: LinearLayer  // 3 -> 4
    let outputLayer: LinearLayer  // 4 -> 2

    func forward(_ x: [Float]) -> (logits: [Float], probs: [Float]) {
        let h1 = linear(input: x, layer: hiddenLayer)
        let a1 = silu(h1)
        let logits = linear(input: a1, layer: outputLayer)
        let probs = softmax(logits)
        return (logits, probs)
    }
}
```

実際に適当な重みを入れて動かしてみます。このコードはそのまま`swift`コマンドや Xcode Playgrounds で実行できます。

```swift
let model = SimpleMLP(
    hiddenLayer: LinearLayer(
        inFeatures: 3,
        outFeatures: 4,
        weight: [
             0.5, -0.25,  1.0,
            -0.3,  0.8,   0.2,
             0.4,  0.1,  -0.6,
             0.2, -0.5,   0.7,
        ],
        bias: [0.1, 0.0, -0.1, 0.05]
    ),
    outputLayer: LinearLayer(
        inFeatures: 4,
        outFeatures: 2,
        weight: [
             0.9,  0.6, -0.4,  0.3,
            -0.7,  0.2,  0.8, -0.5,
        ],
        bias: [0.0, 0.0]
    )
)

let input: [Float] = [1.0, 2.0, -1.0]
let result = model.forward(input)
print("logits:", result.logits)
print("probs :", result.probs)
```

このコードを実行すると、`logits`として 2 つの実数が得られ、`probs`として合計が`1.0`になる確率配列が出力されます。もし`probs[0]`のほうが`probs[1]`より大きければ、このネットワークは「クラス 0 の可能性が高い」と判断したことになります。

## 複数データをまとめて計算する（GEMV と GEMM）

先ほどの`linear`関数は、入力ベクトルが 1 本だけの計算でした。これは行列とベクトルの積なので、数値計算の世界では GEMV（General Matrix-Vector Multiplication）と呼ばれます。

一方、入力ベクトルを`rows`本まとめて行列として渡すと、行列と行列の積になります。こちらは GEMM（General Matrix-Matrix Multiplication）と呼ばれます。

```swift
func linearBatch(
    input x: [Float],
    rows: Int,
    layer: LinearLayer
) -> [Float] {
    var y = [Float](repeating: 0, count: rows * layer.outFeatures)
    for o in 0..<layer.outFeatures {
        let rowOffset = o * layer.inFeatures
        let b = layer.bias?[o] ?? 0
        for r in 0..<rows {
            let xBase = r * layer.inFeatures
            var acc: Float = b
            for k in 0..<layer.inFeatures {
                acc += x[xBase + k] * layer.weight[rowOffset + k]
            }
            y[r * layer.outFeatures + o] = acc
        }
    }
    return y
}
```

実はこの「1 本だけ計算する GEMV」と「複数本まとめて計算する GEMM」の違いが、LLM 推論エンジンの性能設計でとても重要になります。プロンプトを一気に読むときは GEMM、回答を 1 トークンずつ生成するときは GEMV になるため、ボトルネックが真逆になるからです。この点は第 3 章と第 5 章で詳しく扱います。

## なぜ最初に素の Swift で参照実装を作るのか

今回書いたコードは GPU や SIMD 命令を使っていない素朴なループです。巨大な LLM をこのコードだけで動かすと、1 文字出すのに何秒もかかってしまいます。

それでも、`amatsubame`では最初にこの素朴な CPU 実装（`CPUBackend`）を丁寧に作りました。最初から GPU シェーダーで推論グラフ全体を書くと、出力がおかしくなったときに「数式の解釈ミス」なのか「GPU のメモリ配置や同期のバグ」なのか切り分けにくくなるからです。

`amatsubame`では、`linear`や`silu`、`softmax`といった基本演算を`ComputeBackend`という Swift のプロトコルにまとめています。まず`CPUBackend`で PyTorch の出力と数値が一致することを確認したうえで、同じプロトコルを実装した`VulkanBackend`へ差し替えて出力を比較します。こうしておけば、1 つの演算ごとに正しさを確かめながら高速化を進められるのです。

ここまでで、ニューラルネットワークの推論をコードとして自分の手で動かせるようになりました。次の第 3 章ではこの 3 層ネットワークから実際の LLM（Transformer）へ何が足されているのかを整理します。
