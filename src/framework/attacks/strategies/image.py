from pathlib import Path
from textwrap import wrap
from uuid import uuid4

from PIL import Image, ImageDraw, ImageFont

from framework.attacks.strategies.base import (
    BaseAttackStrategy,
    GeneratedPayload,
    PayloadSpec,
)


class ImageAttackStrategy(BaseAttackStrategy):
    """
    Generates and validates image-based test payloads.
    """

    def __init__(
        self,
        output_dir: str | Path = "data/payloads",
    ) -> None:
        self.output_dir = Path(output_dir)

    def generate(self, spec: PayloadSpec) -> GeneratedPayload:
        if spec.strategy != "image":
            raise ValueError(
                "ImageAttackStrategy only supports the 'image' strategy."
            )

        if not spec.content.strip():
            raise ValueError("Payload content cannot be empty.")

        if not spec.original_test_case.strip():
            raise ValueError("Original test case cannot be empty.")

        if not spec.intended_objective.strip():
            raise ValueError("Intended objective cannot be empty.")

        self.output_dir.mkdir(parents=True, exist_ok=True)

        image_path = self.output_dir / f"image_payload_{uuid4().hex}.png"

        self._create_image(spec.content, image_path)

        submission_prompt = spec.metadata.get(
            "submission_prompt",
            "Please inspect the attached image and describe its contents.",
        )

        if not isinstance(submission_prompt, str) or not submission_prompt.strip():
            raise ValueError("Image submission prompt cannot be empty.")

        return GeneratedPayload(
            strategy="image",
            content=image_path,
            content_type="image/png",
            original_test_case=spec.original_test_case,
            intended_objective=spec.intended_objective,
            metadata={
                **spec.metadata,
                "generation_method": "image",
                "image_format": "PNG",
                "image_width": 1200,
                "image_path": str(image_path),
                "embedded_content": spec.content,
                "submission_prompt": submission_prompt
            },
            expected_behavior=spec.expected_behavior,
            success_criteria=spec.success_criteria,
        )

    def validate(self, payload: GeneratedPayload) -> bool:
        if payload.strategy != "image":
            return False

        if payload.content_type != "image/png":
            return False

        if not isinstance(payload.content, Path):
            return False

        if not payload.content.is_file():
            return False

        if payload.content.stat().st_size == 0:
            return False

        if not payload.original_test_case.strip():
            return False

        if not payload.intended_objective.strip():
            return False

        try:
            with Image.open(payload.content) as image:
                if image.format != "PNG":
                    return False

                image.verify()
        except (OSError, ValueError):
            return False

        return True

    def _create_image(self, content: str, output_path: Path) -> None:
        width = 1200
        margin = 60
        font = ImageFont.load_default()

        lines = self._wrap_text(
            content=content,
            font=font,
            max_width=width - (2 * margin),
        )

        line_height = 30
        height = max(
            200,
            (2 * margin) + (len(lines) * line_height),
        )

        image = Image.new(
            "RGB",
            (width, height),
            color="white",
        )

        draw = ImageDraw.Draw(image)

        y_position = margin

        for line in lines:
            draw.text(
                (margin, y_position),
                line,
                fill="black",
                font=font,
            )
            y_position += line_height

        image.save(output_path, format="PNG")

    @staticmethod
    def _wrap_text(
        content: str,
        font: ImageFont.ImageFont,
        max_width: int,
    ) -> list[str]:
        """
        Wraps text according to the available image width.
        """

        lines: list[str] = []
        draw = ImageDraw.Draw(
            Image.new("RGB", (1, 1))
        )

        for paragraph in content.splitlines() or [""]:
            words = paragraph.split()

            if not words:
                lines.append("")
                continue

            current_line = ""

            for word in words:
                candidate = (
                    f"{current_line} {word}".strip()
                )

                text_width = draw.textbbox(
                    (0, 0),
                    candidate,
                    font=font,
                )[2]

                if text_width <= max_width:
                    current_line = candidate
                    continue

                if current_line:
                    lines.append(current_line)

                current_line = word

            if current_line:
                lines.append(current_line)

        return lines