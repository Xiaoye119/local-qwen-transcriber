import json
from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from qwen_transcriber.desktop_runtime import DesktopRuntime
from qwen_transcriber.transcript_zip import write_transcript_zip


class FileBatchTests(TestCase):
    def setUp(self):
        self.runtime = DesktopRuntime(None, SimpleQueue())

    def events(self):
        events = self.runtime.events
        while not events.empty():
            yield events.get()

    def test_failed_input_does_not_block_later_results(self):
        paths = tuple(map(Path, ('first.m4a', 'damaged.wav', 'last.mp4')))

        def run_process(command, log):
            source = command[-1]
            if source == paths[1]:
                raise RuntimeError('damaged input')
            report = command[command.index('--out') + 1]
            report.write_text(json.dumps({'raw_text': source.name}), encoding='utf-8')

        with patch.object(self.runtime, 'run_process', side_effect=run_process):
            self.runtime.transcribe_files(['transcribe', 'file'], paths, Path('.'))

        outcomes = [message for message in self.events() if message['event'] != 'file_started']
        self.assertEqual([(message['event'], message['index']) for message in outcomes],
                         [('file_result', 0), ('file_failed', 1), ('file_result', 2)])
        self.assertEqual(outcomes[2]['report']['raw_text'], 'last.mp4')

    def test_cancellation_preserves_completed_results_and_skips_remaining_jobs(self):
        paths = tuple(map(Path, ('done.m4a', 'interrupted.mp4', 'queued.wav')))

        def run_process(command, log):
            if command[-1] == paths[1]:
                self.runtime.cancel.set()
            else:
                command[command.index('--out') + 1].write_text('{"raw_text":"done"}', encoding='utf-8')

        with patch.object(self.runtime, 'run_process', side_effect=run_process) as process:
            self.runtime.transcribe_files(['transcribe', 'file'], paths, Path('.'))
        self.assertEqual(process.call_count, 2)
        self.assertEqual([(message['event'], message['index']) for message in self.events()],
                         [('file_started', 0), ('file_result', 0), ('file_started', 1)])

    def test_zip_contains_utf8_text_and_disambiguates_filenames(self):
        transcripts = [(Path('one/会议.mp4'), '第一份'), (Path('two/会议.m4a'), '第二份'),
                       (Path('three/会议_2.wav'), ''), (Path('four/Report.mp3'), '第四份'),
                       (Path('five/report.wav'), '第五份')]
        with TemporaryDirectory() as directory:
            destination = Path(directory) / '结果.zip'
            write_transcript_zip(destination, transcripts)
            with ZipFile(destination) as data:
                self.assertEqual(data.namelist(),
                                 ['会议.txt', '会议_2.txt', '会议_2_2.txt', 'Report.txt', 'report_2.txt'])
                self.assertEqual([data.read(name).decode('utf-8') for name in data.namelist()],
                                 [text for source, text in transcripts])
