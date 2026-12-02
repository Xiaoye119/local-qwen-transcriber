import io
import json
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

import av

from qwen_transcriber.douyin_download import (
    audio_details, audio_filename, download_audio, extract_video_audio, parse_links,
)


URL = 'https://www.douyin.com/video/7709492721560077670'
VIDEO_URL = 'https://douyin.snaptik.fit/video'
INFO = {'title': '标题：会议/汇报?', 'statistics': {'aweme_id': '7709492721560077670'},
        'duration': 1000, 'music_duration': 60000,
        'download_link': {'mp3': 'https://douyin.snaptik.fit/music', 'no_watermark': VIDEO_URL}}


def media_bytes(audio_codec='aac', with_video=True):
    """A one-second video fixture, independent of remote services and ffmpeg CLI."""
    result = io.BytesIO()
    with av.open(result, 'w', format='matroska' if audio_codec == 'flac' else 'mp4') as target:
        video = target.add_stream('mpeg4', rate=25) if with_video else None
        if video:
            video.width = video.height = 32
            video.pix_fmt = 'yuv420p'
        audio = target.add_stream(audio_codec, rate=48000) if audio_codec else None
        if audio:
            audio.layout = 'mono'
        for index in range(25):
            if video:
                frame = av.VideoFrame(32, 32, 'yuv420p')
                for plane in frame.planes:
                    plane.update(bytes([128]) * plane.buffer_size)
                frame.pts = index
                frame.time_base = Fraction(1, 25)
                for packet in video.encode(frame):
                    target.mux(packet)
            if audio:
                frame = av.AudioFrame(format='fltp', layout='mono', samples=1920)
                for plane in frame.planes:
                    plane.update(bytes(plane.buffer_size))
                frame.sample_rate = 48000
                frame.pts = index * 1920
                frame.time_base = Fraction(1, 48000)
                for packet in audio.encode(frame):
                    target.mux(packet)
        for stream in (video, audio):
            if stream:
                for packet in stream.encode(None):
                    target.mux(packet)
    return result.getvalue()


class DouyinDownloadTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.video = media_bytes()

    def test_extracts_shared_links_and_deduplicates(self):
        text = ('复制打开抖音 ' + URL + '?share=1\n' + URL + '\n'
                'https://v.douyin.com/b9gNL2M97_Q/ ：作品\n'
                'https://v.douyin.com/b9gNL2M97_Q\nhttps://example.com/video/123')
        self.assertEqual(parse_links(text), [URL, 'https://v.douyin.com/b9gNL2M97_Q/'])

    def test_filename_is_windows_safe_and_title_based(self):
        filename = audio_filename('  会议:/<>|?*\\  内容. ', '123')
        self.assertTrue(filename.startswith('会议'))
        self.assertTrue(filename.endswith('[123]'))
        self.assertFalse(any(character in filename for character in '<>:"/\\|?*'))

    def test_download_uses_video_not_background_music_and_preserves_existing_file(self):
        with TemporaryDirectory() as directory:
            destination = Path(directory)
            name = audio_filename(INFO['title'], INFO['statistics']['aweme_id']) + '.m4a'
            existing = destination / name
            existing.write_bytes(b'existing')
            responses = [io.BytesIO(json.dumps(INFO).encode()), io.BytesIO(self.video)]
            with patch('qwen_transcriber.douyin_download.urlopen', side_effect=responses) as request:
                result = download_audio(URL, destination, Event())
            self.assertEqual(request.call_args_list[1].args[0].full_url, VIDEO_URL)
            self.assertEqual(existing.read_bytes(), b'existing')
            saved = Path(result['audio_path'])
            self.assertNotEqual(saved, existing)
            self.assertEqual(saved.suffix, '.m4a')
            with av.open(str(saved)) as container:
                self.assertFalse(container.streams.video)
                self.assertEqual(container.streams.audio[0].codec_context.name, 'aac')
                duration = sum(frame.samples / frame.sample_rate for frame in container.decode(audio=0))
            self.assertEqual(result['title'], INFO['title'])
            self.assertEqual(result['source_url'], URL)
            self.assertEqual(result['duration_seconds'], round(duration, 3))
            self.assertAlmostEqual(duration, 1, delta=0.03)
            self.assertEqual(len(list(destination.iterdir())), 2)
            # Stream copy must preserve the AAC packet payloads, without re-encoding.
            with av.open(io.BytesIO(self.video)) as source, av.open(str(saved)) as output:
                source_packets = [bytes(p) for p in source.demux(audio=0) if p.dts is not None]
                output_packets = [bytes(p) for p in output.demux(audio=0) if p.dts is not None]
            self.assertEqual(source_packets, output_packets)

    def test_watermarked_video_is_used_when_unwatermarked_video_is_missing(self):
        info = dict(INFO, download_link={'mp3': 'https://example.com/music', 'watermark': VIDEO_URL})
        with TemporaryDirectory() as directory:
            responses = [io.BytesIO(json.dumps(info).encode()), io.BytesIO(self.video)]
            with patch('qwen_transcriber.douyin_download.urlopen', side_effect=responses) as request:
                result = download_audio(URL, directory, Event())
            self.assertEqual(request.call_args_list[1].args[0].full_url, VIDEO_URL)
            self.assertTrue(Path(result['audio_path']).is_file())

    def test_cancel_during_download_removes_partial_file(self):
        cancel = Event()

        class CancelledVideo(io.BytesIO):
            def read(self, size=-1):
                cancel.set()
                return super().read(size)

        with TemporaryDirectory() as directory:
            responses = [io.BytesIO(json.dumps(INFO).encode()), CancelledVideo(self.video)]
            with patch('qwen_transcriber.douyin_download.urlopen', side_effect=responses):
                with self.assertRaises(InterruptedError):
                    download_audio(URL, Path(directory), cancel)
            self.assertFalse(list(Path(directory).iterdir()))

    def test_cancel_during_audio_extraction_cleans_both_temporary_files(self):
        cancel = Event()

        def cancel_extract(video, audio, event):
            cancel.set()
            return extract_video_audio(video, audio, event)

        with TemporaryDirectory() as directory:
            responses = [io.BytesIO(json.dumps(INFO).encode()), io.BytesIO(self.video)]
            with patch('qwen_transcriber.douyin_download.urlopen', side_effect=responses), \
                    patch('qwen_transcriber.douyin_download.extract_video_audio', side_effect=cancel_extract):
                with self.assertRaises(InterruptedError):
                    download_audio(URL, directory, cancel)
            self.assertFalse(list(Path(directory).iterdir()))

    def test_wrong_video_and_music_only_response_are_rejected(self):
        for info in (dict(INFO, statistics={'aweme_id': '123'}), dict(INFO, download_link={}),
                     dict(INFO, download_link={'mp3': 'https://example.com/music'})):
            with self.subTest(info=info), TemporaryDirectory() as directory:
                with patch('qwen_transcriber.douyin_download.urlopen', return_value=io.BytesIO(json.dumps(info).encode())) as request:
                    with self.assertRaises(ValueError):
                        download_audio(URL, Path(directory), Event())
                self.assertEqual(request.call_count, 1)
                self.assertFalse(list(Path(directory).iterdir()))

    def test_timeout_removes_partial_file(self):
        class TimedOutVideo(io.BytesIO):
            def read(self, size=-1):
                raise TimeoutError('connection stalled')

        with TemporaryDirectory() as directory:
            responses = [io.BytesIO(json.dumps(INFO).encode()), TimedOutVideo()]
            with patch('qwen_transcriber.douyin_download.urlopen', side_effect=responses):
                with self.assertRaises(TimeoutError):
                    download_audio(URL, Path(directory), Event())
            self.assertFalse(list(Path(directory).iterdir()))

    def test_invalid_media_is_never_published(self):
        with TemporaryDirectory() as directory:
            responses = [io.BytesIO(json.dumps(INFO).encode()), io.BytesIO(b'not media')]
            with patch('qwen_transcriber.douyin_download.urlopen', side_effect=responses):
                with self.assertRaises(av.error.InvalidDataError):
                    download_audio(URL, Path(directory), Event())
            self.assertFalse(list(Path(directory).iterdir()))

    def test_missing_audio_or_video_stream_is_rejected(self):
        for content in (media_bytes(audio_codec=None), media_bytes(with_video=False)):
            with self.subTest(size=len(content)), TemporaryDirectory() as directory:
                responses = [io.BytesIO(json.dumps(INFO).encode()), io.BytesIO(content)]
                with patch('qwen_transcriber.douyin_download.urlopen', side_effect=responses):
                    with self.assertRaisesRegex(ValueError, '没有可用音轨'):
                        download_audio(URL, directory, Event())
                self.assertFalse(list(Path(directory).iterdir()))

    def test_extracted_duration_mismatch_is_rejected_and_cleaned(self):
        with TemporaryDirectory() as directory:
            responses = [io.BytesIO(json.dumps(INFO).encode()), io.BytesIO(self.video)]
            with patch('qwen_transcriber.douyin_download.urlopen', side_effect=responses), \
                    patch('qwen_transcriber.douyin_download.audio_details', return_value=(12.0, '.m4a')):
                with self.assertRaisesRegex(ValueError, '时长与视频音轨不符'):
                    download_audio(URL, directory, Event())
            self.assertFalse(list(Path(directory).iterdir()))

    def test_mp3_track_is_remuxed_without_reencoding(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'video.mp4'
            output = Path(directory) / 'audio.part'
            source.write_bytes(media_bytes(audio_codec='mp3'))
            duration, suffix = extract_video_audio(source, output, Event())
            self.assertEqual(suffix, '.mp3')
            self.assertAlmostEqual(duration, 1, delta=0.03)
            with av.open(str(source)) as video, av.open(str(output)) as audio:
                self.assertFalse(audio.streams.video)
                video_packets = [bytes(p) for p in video.demux(audio=0) if p.dts is not None]
                audio_packets = [bytes(p) for p in audio.demux(audio=0) if p.dts is not None]
            self.assertEqual(video_packets, audio_packets)

    def test_other_codec_decodes_to_pcm_wav(self):
        with TemporaryDirectory() as directory:
            responses = [io.BytesIO(json.dumps(INFO).encode()), io.BytesIO(media_bytes(audio_codec='flac'))]
            with patch('qwen_transcriber.douyin_download.urlopen', side_effect=responses):
                result = download_audio(URL, directory, Event())
            saved = Path(result['audio_path'])
            self.assertEqual(saved.suffix, '.wav')
            duration, suffix = audio_details(saved, Event())
            self.assertAlmostEqual(duration, 1, places=3)
            self.assertEqual(suffix, '.wav')
            with av.open(str(saved)) as container:
                self.assertEqual(container.streams.audio[0].codec_context.name, 'pcm_s16le')
            self.assertEqual(len(list(Path(directory).iterdir())), 1)
