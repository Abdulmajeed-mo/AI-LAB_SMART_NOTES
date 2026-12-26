from types import SimpleNamespace
from unittest.mock import patch

from django.test import TestCase, override_settings
from django.urls import reverse

from .models import Note


class NoteTests(TestCase):
    def setUp(self):
        self.note = Note.objects.create(title="Python lists", body="A list keeps items in order.")

    def test_list_page_shows_the_note(self):
        response = self.client.get(reverse("note_list"))
        self.assertContains(response, "Python lists")

    def test_detail_page_shows_the_body(self):
        response = self.client.get(reverse("note_detail", args=[self.note.pk]))
        self.assertContains(response, "A list keeps items in order.")

    def test_can_create_a_note(self):
        self.client.post(reverse("note_create"), {"title": "Django", "body": "A web framework."})
        self.assertTrue(Note.objects.filter(title="Django").exists())


    def test_search_finds_words_in_the_title_and_body(self):
        Note.objects.create(title="Shopping", body="Milk and bread")

        response = self.client.get(reverse("note_list"), {"q": "milk"})

        self.assertContains(response, "Shopping")
        self.assertNotContains(response, "Python lists")

    def test_can_edit_a_note(self):
        url = reverse("note_edit", args=[self.note.pk])
        self.assertContains(self.client.get(url), self.note.title)

        response = self.client.post(url, {"title": "Updated", "body": "New body."})

        self.assertRedirects(response, reverse("note_detail", args=[self.note.pk]))
        self.note.refresh_from_db()
        self.assertEqual(self.note.title, "Updated")
        self.assertEqual(self.note.body, "New body.")

    def test_delete_get_escapes_title_and_keeps_note(self):
        self.note.title = "<b>Test</b>"
        self.note.save()
        response = self.client.get(reverse("note_delete", args=[self.note.pk]))

        self.assertContains(response, "&lt;b&gt;Test&lt;/b&gt;")
        self.assertNotContains(response, self.note.title)
        self.assertTrue(Note.objects.filter(pk=self.note.pk).exists())

    def test_delete_post_deletes_note_and_redirects(self):
        response = self.client.post(reverse("note_delete", args=[self.note.pk]))

        self.assertFalse(Note.objects.filter(pk=self.note.pk).exists())
        self.assertRedirects(response, reverse("note_list"))


@override_settings(AI_PRACTICE_MODE=True)
class AITests(TestCase):
    def setUp(self):
        self.note = Note.objects.create(title="Lists", body="Lists keep items in order.")
        client = patch("notes.ai.anthropic.Anthropic")
        self.addCleanup(client.stop)
        self.api = client.start()
        self.messages = self.api.return_value.messages

    def url(self, name):
        return reverse(name, args=[self.note.pk])


class SummaryTests(AITests):
    def test_practice_summary_is_saved_and_displayed(self):
        url = self.url("note_summarize")
        self.assertEqual(self.client.get(url).status_code, 405)
        response = self.client.post(url, follow=True)
        self.note.refresh_from_db()
        self.assertIn("Practice mode", self.note.summary)
        self.assertContains(response, self.note.summary)
        self.api.assert_not_called()

    @override_settings(AI_PRACTICE_MODE=False, AI_MODEL="test-model")
    def test_summary_uses_configured_model_and_text_blocks(self):
        self.messages.create.return_value = SimpleNamespace(
            stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text="Ordered items.")],
        )
        self.client.post(self.url("note_summarize"))
        self.note.refresh_from_db()
        self.assertEqual(self.note.summary, "Ordered items.")
        self.assertEqual(self.messages.create.call_args.kwargs["model"], "test-model")
