"""Acceptance cases for shared GPU backends in the desktop UI."""
from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, PropertyMock, patch

from qwen_transcriber.desktop_runtime import DesktopRuntime, Job


class GPUResidencyTests(TestCase):
    def setUp(self):
        self.runtime = DesktopRuntime(Path('installed-runtime'), SimpleQueue())
        self.runtime.resident = Mock()
        self.runtime.resident.active.return_value = {}
        self.runtime.healthy = Mock(return_value=False)

    def test_same_model_for_file_and_both_qwen_dictation_modes(self):
        self.assertEqual(Job('qwen17', source=Path('audio.wav')).asr, 'vllm')
        self.assertEqual(Job('qwen17').asr, 'vllm')
        self.assertEqual(Job('vllm').asr, 'vllm')
        self.assertEqual(Job('whisper-turbo').asr, 'whisper')

    def test_switch_requires_explicit_unload(self):
        self.runtime.resident.active.return_value = {'vllm': {'ready': True}}
        with self.assertRaisesRegex(RuntimeError, '卸载'):
            self.runtime.execute(Job('whisper-turbo'))
        self.runtime.resident.stop.assert_not_called()

    def test_stopping_listener_never_stops_models(self):
        with patch.object(self.runtime, 'execute'):
            self.runtime.cancel.set()
            self.runtime.run(Job('vllm'))
        self.runtime.resident.stop.assert_not_called()
        self.assertTrue(self.runtime.events.get()['cancelled'])

    def test_unload_is_explicit(self):
        self.runtime.execute(Job('vllm', action='unload'))
        self.assertEqual({call.args[0] for call in self.runtime.resident.stop.call_args_list},
                         {'vllm', 'whisper', 'corrector'})

    def test_reuse_keeps_existing_process_and_port(self):
        self.runtime.resident.active.return_value = {
            'vllm': {'pid': 42, 'creation': 10, 'port': 18817, 'ready': True}
        }
        self.runtime.healthy.return_value = True
        with patch('qwen_transcriber.desktop_runtime.process_creation', return_value=10), \
                patch.object(self.runtime, 'launch') as launch:
            self.assertEqual(self.runtime.service('vllm', [], 19000, 0, 'ASR', None), 18817)
        launch.assert_not_called()
        self.runtime.resident.stop.assert_not_called()

    def test_preload_starts_only_selected_asr_and_enabled_corrector(self):
        with patch.object(DesktopRuntime, 'has_vllm', new_callable=PropertyMock, return_value=True), \
                patch.object(DesktopRuntime, 'has_corrector', new_callable=PropertyMock, return_value=True), \
                patch.object(self.runtime, 'service', side_effect=[18817, 18000, 18817]) as service:
            self.runtime.execute(Job('qwen17', correction=True, action='preload'))
            self.assertEqual([call.args[0] for call in service.call_args_list], ['vllm', 'corrector'])
            self.runtime.execute(Job('qwen17', action='preload'))
            self.assertEqual([call.args[0] for call in service.call_args_list], ['vllm', 'corrector', 'vllm'])

    def test_legacy_cpu_corrector_is_never_reused(self):
        self.runtime.resident.active.return_value = {
            'corrector': {'pid': 42, 'creation': 10, 'port': 8123, 'ready': True}
        }
        self.runtime.healthy.return_value = True
        with TemporaryDirectory() as directory:
            log = Path(directory, 'corrector.log')
            log.write_text('offloaded 0/25 layers to GPU\nCPU model buffer size', encoding='utf-8')
            with patch('qwen_transcriber.desktop_runtime.process_creation', return_value=10):
                with self.assertRaisesRegex(RuntimeError, 'CUDA0'):
                    self.runtime.service('corrector', [], 8123, 0, 'corrector', log)
        self.runtime.resident.mark_ready.assert_not_called()
        self.runtime.resident.stop.assert_not_called()

    def test_correction_requires_full_cuda_offload(self):
        command = self.runtime.corrector_command(18123)
        self.assertEqual(command[command.index('-ngl') + 1], 'all')
        self.assertEqual(command[command.index('--device') + 1], 'CUDA0')
        self.assertEqual(command[command.index('--cache-ram') + 1], '0')
        self.assertIn('llama-cuda', command[0].parts)

    def test_asr_forbids_cpu_offload(self):
        command = self.runtime.vllm_command(18817)
        self.assertEqual(command[command.index('--cpu-offload-gb') + 1], '0')
