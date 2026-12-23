"""SHA-256 manifest for the V05 inference assets."""

# Keys are local paths under TURNLILT_MODELS. Keep the ONNX external-data names.
MODELS = {
    "xasr": {
        "xasr/encoder.int8.onnx": "908596dcc137a73b95be908ca55e88caa1b3dbbe8027c171615f4b0609c5eb1e",
        "xasr/decoder.onnx": "a1cbc9eac2d5e3fb6617a218c67ad6daaa7f4e0fd225f08b2c22ab0413c8c257",
        "xasr/joiner.int8.onnx": "aedb7fa697b2ab43f20499826fff7c997eea7d67db77be97769aeeeb726e63b3",
        "xasr/tokens.txt": "b818a60878b9aae978cbb8ad594acbd403d76d1af2e31ef4197c84e2dbdba27c",
    },
    "term": {
        "term/term.gguf": "74042770d9dec333f8d800d6c85139a2e2b97714014342353efafcc140ebda73",
    },
    "moss": {
        "moss/browser_poc_manifest.json": "097d80e993dc29f0bae427590b4f77084a161cb578b50d82c29f455d5faa9eee",
        "moss/tokenizer.model": "c353ee1479b536bf414c1b247f5542b6607fb8ae91320e5af1781fee200fddff",
        "moss/moss_tts_prefill.onnx": "d56126dcd0574c2f15d98fc6b35eda68d0386b5bd9c5e38e28548d6f2ea8f3db",
        "moss/moss_tts_decode_step.onnx": "698cbc2fc1c2feca16e5895614ed52bbb32ded10f236c076f477b2e69abf32d8",
        "moss/moss_tts_local_fixed_sampled_frame.onnx": "40cdb00efc171c450cf91468e01429caa41b0252222cd308e978f58fe354afa8",
        "moss/moss_tts_global_shared.data": "bce8312c3df6a44545302cae229b61054fe0672e0b252ba59cba47adeed831dc",
        "moss/moss_tts_local_shared.data": "bae7782032c0fb12490ab42afe009f87ae6c75a0f0596fc7b5c08e4d5ee93916",
        "moss/moss_audio_tokenizer_decode_step.onnx": "9527c86a29e1837edec1f74db57d5eeaadb3a715af3382703566460afed25855",
        "moss/moss_audio_tokenizer_decode_shared.data": "e69d52e0f4e84ca27850557ee54face46632d3a5a16c89bd246c7c408466dcad",
    },
    "vad": {"silero.onnx": "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"},
    "smart": {"smart-turn-v3.2-cpu.onnx": "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"},
}
