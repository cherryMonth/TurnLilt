import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
import wave
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from turnlilt.backends import Adapter, Live, Synthesizer, floats, model_path, pieces, prepare, unstable
from turnlilt.backends.__main__ import _import_model
from turnlilt.backends.convert_termft import check_math
from turnlilt.backends.manifest import MODELS
from turnlilt.backends.models import ModelAssetsError, asset_target


def sha256(data):
    return hashlib.sha256(data).hexdigest()


class ModelFilesTests(unittest.TestCase):
    def test_pinned_path_rejects_missing_and_changed_file(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            "os.environ", TURNLILT_MODELS=directory
        ), patch.dict(MODELS, {"content": {"test.onnx": sha256(b"approved")}}):
            asset = Path(directory) / "test.onnx"
            with self.assertRaisesRegex(ModelAssetsError, "Missing model file"):
                model_path("content")
            asset.write_bytes(b"approved")
            self.assertEqual(model_path("content"), asset)
            asset.write_bytes(b"changed")
            with self.assertRaisesRegex(ModelAssetsError, "SHA-256 mismatch"):
                model_path("content")

    def test_group_verifies_its_external_data(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            "os.environ", TURNLILT_MODELS=directory
        ), patch.dict(MODELS, {
            "moss": {
                "moss/test.onnx": sha256(b"graph"),
                "moss/test.data": sha256(b"external data"),
            }
        }):
            root = Path(directory) / "moss"
            root.mkdir()
            (root / "test.onnx").write_bytes(b"graph")
            with self.assertRaisesRegex(ModelAssetsError, "test.data"):
                model_path("moss")
            (root / "test.data").write_bytes(b"external data")
            self.assertEqual(model_path("moss"), root)

    def test_absolute_root_and_containment_are_enforced(self):
        with patch.dict("os.environ", TURNLILT_MODELS="relative/models"):
            with self.assertRaisesRegex(ModelAssetsError, "absolute directory"):
                model_path("vad")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ModelAssetsError, "outside"):
                asset_target(Path(directory), "../outside.onnx")

    def test_import_validates_and_preserves_an_existing_target(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(MODELS, {
            "content": {"subdir/imported.bin": sha256(b"approved")},
        }):
            root = Path(directory) / "weights"
            source = Path(directory) / "upstream.bin"
            target = root / "subdir" / "imported.bin"
            with patch.dict("os.environ", TURNLILT_MODELS=str(root)):
                source.write_bytes(b"bad")
                with self.assertRaisesRegex(ModelAssetsError, "SHA-256 mismatch"):
                    _import_model("content", source, hardlink=False)
                self.assertFalse(root.exists())
                source.write_bytes(b"approved")
                _import_model("content", source, hardlink=False)
                _import_model("content", source, hardlink=False)
                self.assertEqual(target.read_bytes(), b"approved")
                target.write_bytes(b"existing")
                with self.assertRaisesRegex(ModelAssetsError, "SHA-256 mismatch"):
                    _import_model("content", source, hardlink=False)
                self.assertEqual(target.read_bytes(), b"existing")


class SpeechAdapterTests(unittest.TestCase):
    def test_pcm16_conversion_and_review_windows(self):
        pcm = np.array([-32768, 0, 32767], dtype="<i2").tobytes()
        np.testing.assert_array_equal(floats(pcm), np.array([-1, 0, 32767 / 32768], np.float32))
        short = np.arange(40, dtype=np.float32)
        self.assertIs(next(pieces(short)), short)
        long = np.arange(32001, dtype=np.float32)
        split = list(pieces(long, maximum=1))
        self.assertTrue(all(0 < len(part) <= 16000 for part in split))
        np.testing.assert_array_equal(np.concatenate(split), long)

    def test_unstable_filters_loops_without_rewriting(self):
        self.assertTrue(unstable("", 2.0))
        self.assertTrue(unstable("重试" * 5, 2.0))
        self.assertTrue(unstable("你好" * 40, 0.5))
        self.assertFalse(unstable("这次先往左，再往右。", 2.0))

    def test_live_flushes_and_excludes_tail_from_input_count(self):
        model = Mock()
        model.is_ready.side_effect = [True, False, True, False]
        model.get_result.side_effect = ["<blank> 左边", "<s>左边，再往右</s>"]
        live = Live(model)
        stream = model.create_stream.return_value
        self.assertEqual(live.write(np.zeros(320, np.float32)), "左边")
        self.assertEqual(live.first, 20.0)
        self.assertEqual(live.write(np.zeros(160, np.float32), finish=True), "左边，再往右")
        self.assertEqual(live.samples, 480)
        stream.input_finished.assert_called_once()
        self.assertEqual(stream.accept_waveform.call_args.args[0], 16000)
        tail = stream.accept_waveform.call_args.args[1]
        np.testing.assert_array_equal(tail, np.zeros(25600, np.float32))

    def test_streaming_model_is_an_explicit_cpu_load(self):
        sherpa = SimpleNamespace(OnlineRecognizer=Mock())
        folder = Path("xasr-test")
        with patch.dict(sys.modules, {"sherpa_onnx": sherpa}), patch(
            "turnlilt.backends.asr.model_path", return_value=folder
        ) as path:
            recognizer = prepare("x", 3)
        path.assert_called_once_with("xasr")
        self.assertIs(recognizer, sherpa.OnlineRecognizer.from_transducer.return_value)
        options = sherpa.OnlineRecognizer.from_transducer.call_args.kwargs
        self.assertEqual(options["provider"], "cpu")
        self.assertEqual(options["num_threads"], 3)
        self.assertEqual(Path(options["encoder"]), folder / "encoder.int8.onnx")
        self.assertFalse(options["enable_endpoint_detection"])

    def test_review_is_lazy_and_owned_by_adapter(self):
        native = SimpleNamespace(native_version=lambda: "0.6.0", Model=Mock())
        model = native.Model.return_value
        session = model.session.return_value
        session.run.return_value = SimpleNamespace(text=" 右边 ")
        with patch.dict(sys.modules, {"transcribe_cpp": native}), patch(
            "turnlilt.backends.review.model_path", return_value=Path("term.gguf")
        ) as path:
            adapter = Adapter("term")
            path.assert_not_called()
            with self.assertRaises(ValueError):
                adapter.run_piece(np.zeros((20, 2)))
            path.assert_not_called()
            adapter.prepare()
            self.assertEqual(adapter.run_piece(np.zeros(20)), "右边")
            self.assertEqual(adapter.run_piece(np.zeros(40)), "右边")
            path.assert_called_once_with("term")
            native.Model.assert_called_once_with(Path("term.gguf"), backend="cpu")
            model.session.assert_called_once_with(n_threads=6)
            self.assertEqual(session.run.call_args.args[0].dtype, np.float32)
            self.assertEqual(session.run.call_args.kwargs, {"timestamps": "none"})
            adapter.close()
            adapter.close()
            session.close.assert_called_once()
            model.close.assert_called_once()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                adapter.run_piece(np.zeros(20))

    def test_synthesis_validates_and_cancels_before_loading(self):
        with patch("turnlilt.backends.synthesis.model_path") as path:
            synth = Synthesizer(threads=4)
            path.assert_not_called()
            with self.assertRaises(ValueError):
                synth.synthesize(" ")
            cancel = Event()
            cancel.set()
            with self.assertRaises(InterruptedError):
                synth.synthesize("一句话", cancel=cancel)
            path.assert_not_called()

    def test_synthesis_packs_stream_as_stereo_pcm_in_memory(self):
        synth = Synthesizer()
        block = b"\x01\x02\x03\x04" * 4
        with patch.object(synth, "prepare"), patch.object(synth, "_frames", return_value=iter([block])):
            wav = synth.synthesize("一句话")
        with wave.open(io.BytesIO(wav), "rb") as audio:
            self.assertEqual(audio.getframerate(), 48000)
            self.assertEqual(audio.getnchannels(), 2)
            self.assertEqual(audio.getsampwidth(), 2)
            self.assertEqual(audio.readframes(4), block)

    def test_term_converter_arithmetic(self):
        check_math()


if __name__ == "__main__":
    unittest.main()
