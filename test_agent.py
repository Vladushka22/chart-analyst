"""Тесты протокола с подставными ответами. Сетевых запросов нет."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json

import agent
from tools import ChartSession


def answer(name=None, args=None):
    message = dict(role="assistant", content="Проверка")
    if name:
        message.update(function_call=dict(name=name, arguments=args or {}),
                       functions_state_id="test")
    return {"choices": [{"message": message}]}


class Protocol(TestCase):
    def setUp(self):
        self.image = Path("testset/line.png").read_bytes()
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.session = ChartSession(folder.name)
        self.log = []

    def test_invalid(self):
        for value in [b"", b"fake", bytes(10485761)]:
            with self.assertRaises(agent.AgentError):
                agent.prepare_image(value)

    @patch("agent.settings", return_value={})
    def test_no_key(self, _):
        with self.assertRaisesRegex(agent.AgentError, "GIGACHAT"):
            agent.run_agent(self.image, self.session, self.log)

    @patch("agent.requests.request")
    def test_network(self, transport):
        for error in [agent.requests.Timeout(), agent.requests.ConnectionError(),
                      agent.requests.exceptions.SSLError()]:
            transport.side_effect = error
            with self.assertRaises(agent.AgentError):
                agent.request("GET", agent.API)
        transport.side_effect = None
        for code in [400, 401, 403, 429, 503]:
            transport.return_value.status_code = code
            with self.assertRaisesRegex(agent.AgentError, str(code)):
                agent.request("GET", agent.API)

    @patch("agent.request")
    def test_limit(self, request):
        request.return_value = answer("unknown")
        with self.assertRaisesRegex(agent.AgentError, "8"):
            agent.dialogue("id", {}, self.session, self.log, lambda _: None)
        self.assertEqual(len(self.log), 8)
        self.assertTrue(all(x["result"]["status"] == "error" for x in self.log))

    @patch("agent.settings", return_value={"GIGACHAT_CREDENTIALS": "test"})
    @patch("agent.request")
    def test_protocol(self, request, settings):
        truth = json.loads(Path("testset/ground_truth.json").read_text(encoding="utf8"))["line.png"]
        truth.pop("with_labels")
        request.side_effect = [{"access_token": "test"}, {"id": "image"},
                               answer("calc_stats"), answer("save_chart_data", truth),
                               answer("validate_data"), answer("export_csv"),
                               answer("build_chart"), answer("calc_stats"), answer(), {}]
        self.assertEqual(agent.run_agent(self.image, self.session, self.log), "Проверка")
        self.assertEqual([r["result"]["status"] for r in self.log], ["error"] + ["ok"] * 5)
        body = request.call_args_list[-2].kwargs["json"]
        self.assertEqual(body["messages"][0]["attachments"], ["image"])
        self.assertEqual(body["function_call"], "auto")
        self.assertEqual(body["messages"][-2]["functions_state_id"], "test")
        self.assertEqual(body["messages"][-1]["role"], "function")
        self.assertTrue(request.call_args.args[1].endswith("/files/image/delete"))
        self.assertTrue(Path(self.session.csv_path).is_file())
        self.assertTrue(Path(self.session.chart_path).is_file())
