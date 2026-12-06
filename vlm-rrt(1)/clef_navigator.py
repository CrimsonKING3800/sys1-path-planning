import os
import requests

CLEF_STATE = (
    "2D robot path planning snapshot. Green dot=start, red dot=goal, "
    "bright orange dot=current position, black rectangles=obstacles."
)

CLEF_QUESTIONS = {
    "direction": {
        "type": "choice",
        "instructions": (
            "Choose the best 2D direction from the bright orange dot (current position) "
            "toward the red dot (goal) while avoiding black rectangular obstacles."
        ),
        "criteria": {
            "east": "Move right (+x)",
            "northeast": "Move up-right (+x, +y)",
            "north": "Move up (+y)",
            "northwest": "Move up-left (-x, +y)",
            "west": "Move left (-x)",
            "southwest": "Move down-left (-x, -y)",
            "south": "Move down (-y)",
            "southeast": "Move down-right (+x, -y)",
        },
    }
}


class ClefNavigator:
    """System-1 VLM navigator backed by a local Ollama /v1/systemone endpoint."""

    def __init__(self, config, model_name="clef-2k", base_url=None, timeout=120):
        self.config = config
        self.model_name = model_name
        raw_url = base_url or os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
        if not raw_url.startswith(("http://", "https://")):
            raw_url = f"http://{raw_url}"
        self.endpoint = f"{raw_url.rstrip('/')}/v1/systemone"
        self.timeout = timeout

        self.use_mock = False
        self.session = requests.Session()
        self._fails = 0
        self.calls = 0

    def get_vlm_direction(self, leaf_node, image_b64, env, iter_num=0):
        self.calls += 1
        try:
            r = self.session.post(
                self.endpoint,
                json={
                    "model": self.model_name,
                    "state": CLEF_STATE,
                    "images": [image_b64],
                    "questions": CLEF_QUESTIONS,
                },
                timeout=self.timeout,
            )
            r.raise_for_status()
            self._fails = 0
            choice = r.json().get("answers", {}).get("direction", {}).get("choice")
            return choice.strip().lower() if isinstance(choice, str) else None
        except Exception as e:
            self._fails += 1
            if self._fails >= 5:
                raise RuntimeError("Clef failed 5 times in a row") from e
            return None
