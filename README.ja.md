<p align="center"><img src="docs/images/banner.png" alt="koneko-cpu" width="768"></p>

[English](README.md) · [インストール](#インストール) · [録音から声を作る](#録音から声を作る) · [サーバー](#サーバー) · [速度](#速度)

koneko-cpu は [Kitten-TTS 2](https://huggingface.co/KittenML/kitten-tts-2) を CPU で動かし、文章を読み上げます。24 kHz のモノラル WAV に保存するほか、返答の音声を1文ずつ受け取れます。モデルに付属する声、手元の JSON に保存した声、使用の許可を得た録音から作った声を使えます。

## インストール

Python 3.9 以降を用意してください。セットアップから音声生成まで、Python の標準ライブラリと同梱の実行ファイルで動作します。[Releases](https://github.com/nyosegawa/koneko-cpu/releases) から環境に合うアーカイブを選び、SHA256SUMS と照合して展開します。Linux の x64 と arm64 では glibc 2.34 以降、Apple シリコン搭載の Mac では macOS 11 以降が必要です。以降のコマンドは展開先の `koneko-cpu` ディレクトリで実行します。

ソースを使う場合やアーカイブがまだない場合は、CMake 3.20 以降と C++17 対応のコンパイラでビルドします。

```sh
cmake -B build && cmake --build build -j4
ctest --test-dir build --output-on-failure
```

### 手元の声で読み上げる

```sh
python3 tools/setup.py data
python3 tools/generate.py --assets data --voice-file speaker.json --threads 2 \
  --text "I made some tea for you." --wav hello.wav --output result.json
```

### モデルに付属する声を試す

```sh
python3 tools/setup.py data --voices
python3 tools/generate.py --assets data --voice Bella --cache bella.kv --threads 2 \
  --text "That sounds like a really long day." --wav first.wav \
  --text "Do you want to talk about it?" --wav second.wav --output result.json
```

セットアップでは Hugging Face から指定のリビジョンを取得し、バイト数と SHA-256 を照合します。録音から声を作るためのファイルは必要な範囲だけを取得し、範囲ごとに照合します。通信が途切れると再試行し、変換に使った一時ファイルは削除します。途中で終了したときやオプションを追加するときは同じコマンドを実行してください。検証に通ったファイルは再利用します。

| 使い方 | ダウンロード量 | 保存容量 |
|---|---:|---:|
| 手元の JSON で読み上げる | 1,341 MB | 1,349 MB |
| `--clone` で録音から声も作る | 1,884 MB | 1,903 MB |
| どちらかに `--voices` を追加する | +41 MB | +41 MB |

1 MB は100万バイトです。変換中の一時ファイルを含めて約1.7 GB、録音から声を作る場合は約2.6 GB の空きを確保してください。サーバーの稼働中は一時ファイルに約410 MB を使います。声の JSON、KV キャッシュ、生成した音声の分は別に必要です。

## 録音から声を作る

事前に話者の同意を得てください。1人が明瞭に話す1〜120秒の WAV と、実際に話した言葉を正確に書き起こした文章を用意します。モノラルとステレオに対応し、16ビットまたは24ビットの PCM と浮動小数点形式を扱えます。言語モデルは録音全体を使います。デコーダーは先頭4秒を使い、短い録音は繰り返します。録音、声のファイル、キャッシュは非公開で管理してください。

```sh
python3 tools/setup.py data --clone
python3 tools/clone.py recording.wav --weights data/voice.bin --threads 2 \
  --transcript "These are the words in my recording." --output speaker.json
```

最初の読み上げ例で結果を確認できます。別のマシンで基本のセットアップが済んでいれば、作った JSON だけを移せば使えます。声には `transcript`、`reference_tokens`、`speaker`、`prompt_token`、`prompt_feat`、`embedding` が入ります。複数の声を名前ごとに収めたファイルには `--voice NAME` も指定します。

作った声は、録音とは別の言語も話せます。日本語の録音から作った声では、英語、スペイン語、韓国語は明瞭でしたが、中国語は Whisper Base が文字の95%を聞き誤りました。このような組み合わせでは、話したい言語の付属の声から発音だけを借りてください。声質は録音のままで、中国語の誤りは約10%に減りました。

```sh
python3 tools/setup.py data --clone --voices
python3 tools/clone.py recording.wav --weights data/voice.bin --transcript "..." --output speaker-zh.json \
  --read-like ChineseNewsCctv --voices data/cpp/student_w4/voices.json
```

## サーバー

```sh
python3 tools/serve.py --assets data --add-voice narrator=speaker.json --threads 2 --port 8765
```

複数の声を使う場合は `--add-voice` を繰り返します。付属の声なら `--add-voice Bella` と指定できます。サーバーは重みを読み、各声の KV キャッシュとデコーダーを準備してから、ループバックアドレスだけで接続を受け付けます。リクエストは順番に1件ずつ処理します。停止には SIGTERM を送ります。モデルのディレクトリに書き込めない場合は、`--ram` を指定すると、計算用に並べ替えた重みをメモリに保持します。

```sh
base=http://127.0.0.1:8765
curl -fsS "$base/health"
curl -fsS "$base/v1/audio/speech" -H 'Content-Type: application/json' \
  -d '{"input":"Come and sit with me.","voice":"narrator","seed":1,"response_format":"wav"}' -o reply.wav
curl -fsSN "$base/v1/audio/reply" -H 'Content-Type: application/json' \
  -d '{"input":["I made some tea.","Come and sit with me."],"voice":"narrator"}' > reply.ndjson
```

- `GET /health` は状態と声の名前を返します。音声を生成している間は処理が終わるまで待ちます。
- `POST /v1/audio/speech` は `input` に文字列を受け取り、WAV または符号付き16ビットのリトルエンディアンのモノラル PCM を返します。ヘッダーには `X-Sample-Rate`、`X-Seed`、`X-Retries` と、読み飛ばした内容を JSON 配列にした `X-Skipped` が入ります。
- `POST /v1/audio/reply` は `input` に1〜32文の文字列の配列を受け取り、音声ができた順に先頭の文から NDJSON を1行ずつ返します。各行の `audio` を Base64 から戻すと1文分の WAV または PCM になります。行には0から始まる `index`、`sample_rate`、`seed`、`retries`、`skipped` も入ります。
- どちらの POST でも `voice` を省くと最初に登録した声を使います。`seed` は0〜2147483647の整数で既定値は1です。`response_format` は `wav` が既定で `pcm` も選べます。Content-Length を送り、本文は64 KiB 以内、1文は380文字以内にしてください。エラーは JSON の `error` で返します。配信開始後に失敗した場合は最後の行に文の番号とエラーが入ります。切断に備えて届いた文の数も確認してください。

## 言語と文章の扱い

付属する115の声には、アラビア語、中国語、オランダ語、英語、フランス語、ドイツ語、ヒンディー語、インドネシア語、イタリア語、日本語、韓国語、ポーランド語、ポルトガル語、ロシア語、スペイン語、トルコ語の声があります。英語、スペイン語、中国語で文字起こしを比較し、韓国語でも少数の例を試しました。ほかの言語はここでは評価していません。

短い文に分けて入力してください。連続する空白は1つにまとめます。数字、km のような単位、韓国語や中国語に混じる英単語はそのまま渡します。読み方を指定したい数字と単位は、話す言葉で書いてください。http://、https://、www. から始まる ASCII の URL、絵文字、多くの Unicode 記号や制御文字は読み飛ばして報告します。文字や数字が残らなければエラーを返します。トークンに変換できた文字でも正しく発音できるとは限りません。

公式の Python 版 0.9.9 が扱う次の記法を検出すると、公式と同じく `{emo: 1}` を入力の前に入れます。話し方を自由文で指示する欄はありません。1つの声と4言語で `[joyful]` など7種類の指定を試しましたが、声の高さ、大きさ、長さの変化は seed を変えたときと同じ程度でした。効果は期待しないでください。

- 文頭には `[joyful]` のように書きます。括弧の中には mundane、nervous、tender、angry、excited、stern、sad、contemplative、surprised も使えます。
- 文中には `<pause>`、`<sigh>`、`<gasp>`、`<laugh>`、`<giggle>`、`<sob>`、`<scoff>`、`<growl>`、`<um>`、`<gulp>` を置けます。80文字までの強調したい部分を `(((この部分)))` のように囲めます。

## コマンドの結果

`--text` と `--wav` の組を32回まで指定できます。音声トークンだけを得る場合は WAV の指定を省きます。`--cache` は声、モデル、CPU カーネルごとに使い分けます。`--threads` を省略すると、最初の計算時間を測ってスレッド数を選びます。同じビルドと CPU カーネルで seed を固定すると、スレッド数や文の順番を変えても結果は一致します。

再生前に結果の JSON の `chunks` で `terminated`、`failure`、`skipped` を確認してください。公式のサンプリングでは、無音に入ったまま戻らないことがあります。このランタイムでは、続く24個の音声トークンのうち無音を12個(約0.5秒)までに制限するので、それより長い間も短くなります。それでも無音を繰り返す文や見積もった長さを超える文は、seed を変えて最大3回やり直します。`seed`、`retries`、`discarded` に経過が残ります。ゆっくりした発話も再試行の対象になる場合があります。`--max-tokens` の上限は既定で1000で、各試行を途中で打ち切ることがあります。貪欲法、トークン列を指定した再生、プロンプト全体を与えた場合は再試行しません。詳細は `python3 tools/generate.py --help` で確認できます。

## 速度

Muse の EPYC 9D25、2スレッド、空きメモリ718 MB の環境で、以前の CLI に保存済みの声のキャッシュを渡すと、5.64秒の音声に6.61秒、3文で14.36秒の音声に10.83秒かかりました。132コードのデコードだけなら1.67秒で、公式版は6.5秒でした。Muse でのサーバーの速度はまだ測っていません。

EC2 の c8a.xlarge では、同じ英語3文の音声が順に5.64秒、5.20秒、3.52秒になりました。Bella、seed 1、別々のコアに2スレッドを固定し、CLI の起動または HTTP リクエストの開始から各 WAV がそろうまでを3回測った中央値です。単位は秒です。サーバーの起動時間は含みません。CPUQuota 150% で既定の方式を使った場合、起動には中央値で1.06秒かかりました。

| 実行方法と CPU・メモリの上限 | 1文目 | 2文目 | 3文目 |
|---|---:|---:|---:|
| 以前の CLI、声のキャッシュあり、150%、1 GiB | 3.19 | 3.79 | 4.19 |
| サーバー、150%、1 GiB | 2.37 | 4.72 | 5.12 |
| サーバー、140%、768 MiB | 2.54 | 5.07 | 5.50 |

サーバーは最初の1文を先に処理し、残りを最大3文ずつまとめます。150% の環境で最初のデコード中に次の文の生成も始めると、最初の WAV は3.11秒まで遅くなりました。今回の例では最初の音声を再生し終わる前に残りの2文も届きました。最初の文が短い場合や再試行がある場合は再生が途切れることがあります。150% で声を1つ登録し、サーバーと子プロセス2つの RSS を20 ms ごとに合計した最大値は1,006 MiB、待機時は132 MiB でした。RSS には OS が解放できるファイルのページも含みます。

## 精度

英語、スペイン語、中国語の計199か所で、最も確率の高いトークンが公式版と一致したのは EPYC で196か所、Apple M5 で193か所でした。132コードと同じ雑音を使った場合、予測したメル特徴量の差は約0.6%でした。公式版と EPYC 版のデコーダーが出した音声を Whisper Base で文字起こしし、句読点、空白、大文字と小文字の違いを除くと30組中25組が一致しました。どちらにも誤りがありました。14.36秒の録音1件では、全文の359コードと先頭の100コードが公式 Python 版とすべて一致しました。声の似方や自然さはこれらの数値からは判断できません。

## ライセンス

コードには [Apache 2.0](LICENSE) を適用します。第三者の著作物については [NOTICE](NOTICE) と [LICENSE.upstream](LICENSE.upstream) を参照してください。これは KittenML とは関係のない非公式プロジェクトです。重みと声は別途ダウンロードします。利用前に [Stellon Labs Community License](https://huggingface.co/KittenML/kitten-tts-2/blob/c93cb7c271baa51d9ae8204d5277988906f235a2/LICENSE.md) を読み、特に商用利用と配布の条件を確認してください。モデルや出力を使って別のモデルを学習したり蒸留したりしないでください。
