"""Offline regression checks: execute selected definitions without pipeline side effects."""
import ast
import random
import re
import unittest
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path(__file__).with_name('main.py').read_text()
TREE = ast.parse(SOURCE)


def definitions(*names, **extra):
    nodes = [n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name in names]
    scope = dict(re=re, random=random, **extra)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'main.py', 'exec'), scope)
    return SimpleNamespace(**scope)


class RegressionTests(unittest.TestCase):
    def test_direction_is_a_word(self):
        pairs = next(n.value for n in TREE.body if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'DIR_PAIRS' for t in n.targets))
        f = definitions('hall_type2', DIR_PAIRS=ast.literal_eval(pairs))
        for text in ['karar açıklandı', 'kargo geldi', 'artışlar sürüyor']:
            self.assertEqual(f.hall_type2(text), (text, False))
        for text in ['kar açıklandı', 'KÂR açıklandı', 'ARTIŞ oldu', 'İYİLEŞME oldu']:
            changed, ok = f.hall_type2(text)
            self.assertTrue(ok, text)
            self.assertNotEqual(changed, text)

    def test_composite_requires_both_mutations(self):
        for number_ok, direction_ok in [(False, False), (True, False), (False, True), (True, True)]:
            f = definitions('hall_type4',
                            hall_type1=lambda t: (t + ' numeric', number_ok),
                            hall_type2=lambda t: (t + ' direction', direction_ok))
            changed, ok = f.hall_type4('original')
            self.assertEqual(ok, number_ok and direction_ok)
            if not ok:
                self.assertEqual(changed, 'original')

    def test_failed_api_calls_never_make_predictions(self):
        def fail(**kwargs):
            raise RuntimeError('offline')
        client = SimpleNamespace(messages=SimpleNamespace(create=fail),
                                 chat=SimpleNamespace(completions=SimpleNamespace(create=fail)))
        f = definitions('claude_haiku_verdict', 'gpt4o_verdict', 'llama3_verdict',
                        client=client, openai_client=client, together_client=client,
                        MODEL_NAME='test', VERDICT_PROMPT='{doc} {summary}',
                        time=SimpleNamespace(sleep=lambda _: None))
        for name in ['claude_haiku_verdict', 'gpt4o_verdict', 'llama3_verdict']:
            self.assertIsNone(getattr(f, name)('doc', 'summary'))

    def test_incomplete_detector_stops_before_metrics(self):
        class Frame:
            def __len__(self):
                return 2

            def iterrows(self):
                return enumerate([dict(source_document='doc', generated_summary='summary')] * 2)

        f = definitions('run_llm_detector', tqdm=lambda rows, **kw: rows)
        self.assertEqual(f.run_llm_detector(lambda *a: 0, Frame(), 'ok'), [0, 0])
        predictions = iter([1, None])
        with self.assertRaises(RuntimeError):
            f.run_llm_detector(lambda *a: next(predictions), Frame(), 'partial')
        with self.assertRaises(RuntimeError):
            f.run_llm_detector(lambda *a: None, Frame(), 'failed')

    def test_tfidf_fit_corpus_excludes_test(self):
        corpus = next(n.value for n in TREE.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'corpus' for t in n.targets))
        names = {n.id for n in ast.walk(corpus) if isinstance(n, ast.Name)}
        self.assertEqual(names, {'df_val'})

    def test_token_windows_include_tail_and_special_tokens(self):
        windows = []

        class Tensor:
            def to(self, device):
                return self

            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return [[1.0]]

        class Tokenizer:
            def num_special_tokens_to_add(self, pair):
                return 2

            def encode(self, text, add_special_tokens):
                return list(range(len(text)))

            def prepare_for_model(self, window, **kwargs):
                self.assert_budget = len(window) + 2 <= 8
                if not self.assert_budget:
                    raise AssertionError('window exceeds model limit')
                windows.append(window)
                return {'input_ids': Tensor()}

        class Model:
            tokenizer = Tokenizer()
            max_seq_length = 8
            device = 'cpu'

            def eval(self):
                pass

            def __call__(self, features):
                return {'sentence_embedding': Tensor()}

        class NoGrad:
            def __enter__(self):
                pass

            def __exit__(self, *args):
                pass

        weights_seen = []

        class Average:
            def reshape(self, *args):
                return self

        def average(vectors, axis, weights):
            weights_seen.extend(weights)
            return Average()

        f = definitions('encode_full_text', torch=SimpleNamespace(no_grad=NoGrad),
                        np=SimpleNamespace(average=average))
        f.encode_full_text(Model(), 'x' * 601)
        self.assertEqual(sum(windows, []), list(range(601)))
        self.assertEqual(weights_seen[-1], 1)
        windows.clear()
        f.encode_full_text(Model(), '')
        self.assertEqual(windows, [[]])


if __name__ == '__main__':
    unittest.main()
