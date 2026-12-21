import unittest

from src.utils.feedback_utils import remove_feedback_and_state_blocks


class RemoveFeedbackAndStateBlocksTest(unittest.TestCase):
    def test_indented_standalone_feedback_does_not_change_next_indent(self):
        annotated = (
            "theorem example : True := by\n"
            "  /- <feedback>\n"
            "  -- proof state:\n"
            "  ⊢ True\n"
            "  </feedback> -/\n"
            "  trivial\n"
        )
        self.assertEqual(
            remove_feedback_and_state_blocks(annotated),
            "theorem example : True := by\n  trivial",
        )

    def test_multiple_blocks_leave_no_extra_blank_lines(self):
        annotated = (
            "theorem example : True := by\n"
            "  /- <feedback>\n-- proof state:\n⊢ True\n</feedback> -/\n"
            "  have h : True := by trivial\n"
            "  /- <feedback>\n-- proof state:\n⊢ True\n</feedback> -/\n"
            "  exact h\n"
        )
        self.assertEqual(
            remove_feedback_and_state_blocks(annotated),
            "theorem example : True := by\n"
            "  have h : True := by trivial\n"
            "  exact h",
        )

    def test_inline_feedback_preserves_surrounding_code(self):
        annotated = (
            "theorem example : True := by "
            "/- <feedback>\n-- proof state:\n⊢ True\n</feedback> -/ trivial"
        )
        self.assertEqual(
            remove_feedback_and_state_blocks(annotated),
            "theorem example : True := by  trivial",
        )

    def test_standalone_unsolved_goals_block_is_removed_as_a_line(self):
        annotated = (
            "theorem example : True := by\n"
            "  /- <unsolved goals>\n  ⊢ True\n  </unsolved goals> -/\n"
            "  trivial\n"
        )
        self.assertEqual(
            remove_feedback_and_state_blocks(annotated),
            "theorem example : True := by\n  trivial",
        )

    def test_feedback_like_text_in_source_comment_is_preserved(self):
        annotated = (
            "theorem example : True := by\n"
            "  /- This source comment mentions </feedback> literally. -/\n"
            "  /- <feedback>\n"
            "  -- proof state:\n"
            "  ⊢ True\n"
            "  </feedback> -/\n"
            "  trivial\n"
        )
        self.assertEqual(
            remove_feedback_and_state_blocks(annotated),
            "theorem example : True := by\n"
            "  /- This source comment mentions </feedback> literally. -/\n"
            "  trivial",
        )


if __name__ == "__main__":
    unittest.main()
