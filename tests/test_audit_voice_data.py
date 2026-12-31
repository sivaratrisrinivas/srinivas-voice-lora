"""Run with: python -m unittest discover -s tests   (all example messages here are made up)"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_voice_data as av  # noqa: E402
import train_unsloth_sft_dpo as train  # noqa: E402
import voice_client  # noqa: E402

WRAPPED = ("Hi Sam, i built a small tool that reads the logs and tells you which\n"
           "step broke first. it takes about a minute to set up.\n\n- fast\n- free\n\nthanks\nSrini")


class Cleaning(unittest.TestCase):
    def test_unwrap_joins_only_mail_client_breaks(self):
        self.assertEqual(av.unwrap(WRAPPED), WRAPPED.replace("which\nstep", "which step"))

    def test_unwrap_is_stable(self):
        self.assertEqual(av.unwrap(av.unwrap(WRAPPED)), av.unwrap(WRAPPED))

    def test_short_lines_stay(self):
        self.assertEqual(av.unwrap("built this\nhope you like it"), "built this\nhope you like it")

    def test_repeated_links(self):
        self.assertEqual(av.dedupe_urls("see https://a.co https://a.co now"), "see https://a.co now")
        self.assertEqual(av.dedupe_urls("see https://a.co <https://a.co>"), "see https://a.co")
        self.assertEqual(av.dedupe_urls("https://a.co https://a.co/b"), "https://a.co https://a.co/b")


class Checks(unittest.TestCase):
    def test_lost_name(self):
        self.assertEqual(av.missing_greeting_name("Hi Priya, quick one", "I hope this finds you well."), ["Priya"])
        self.assertEqual(av.missing_greeting_name("Hi Priya, quick one", "Dear Priya, I hope"), [])
        self.assertEqual(av.missing_greeting_name("Hi team, quick one", "Dear all"), [])

    def test_known_ai_text(self):
        ai = "I made a small tool that shows which step of the agent run failed first and why it failed"
        rows = [{"id": "a", "text": ai + " thanks"}, {"id": "b", "text": "hii, atleast try it once and tell me what broke for you today ok"}]
        self.assertEqual(av.audit(rows, known_ai=[ai])["matches_known_ai_text"], ["a"])
        self.assertEqual([r["id"] for r in av.clean(rows, [ai])], ["b"])

    def test_rejected_answer_same_as_input(self):
        rows = [{"id": "a", "text": "hey"}, {"id": "b", "text": "yo"}]
        got = av.audit(rows, {"a": "Dear Sir", "b": "Dear Sir"}, {"a": "Dear Sir ", "b": "Greetings"})
        self.assertEqual(got["rejected_answer_is_just_the_input"], ["a"])

    def test_threads_never_split(self):
        rows = [{"id": str(i), "text": "x", "subject": ("Re: " if i % 2 else "") + f"topic {i // 2}"} for i in range(40)]
        train_rows, val = av.split_by_thread(rows)
        self.assertEqual(len(train_rows) + len(val), 40)
        self.assertGreaterEqual(len(val), 6)
        self.assertEqual(av.audit(rows, val_ids=[r["id"] for r in val])["heldout_shares_thread_with_training"], [])
        self.assertEqual(av.audit(rows, val_ids=["0"])["heldout_shares_thread_with_training"], ["0"])


class PromptParity(unittest.TestCase):
    def test_client_sends_the_prompt_the_model_was_trained_on(self):
        for task in ("cold_outreach", "x_reply"):
            self.assertEqual(voice_client.format_rewrite_prompt("a draft", task), train.format_rewrite_prompt("a draft", task))
        self.assertEqual(voice_client.DEFAULT_SYSTEM, train.SYSTEM_V2)


if __name__ == "__main__":
    unittest.main()
