from __future__ import annotations

from agent_libos.config import DEFAULT_CONFIG, AgentLibOSConfig
from agent_libos.config.defaults import CURRENT_CODING_IMAGE_ID, LEGACY_CODING_IMAGE_ID
from agent_libos.images.default_agents.analysis import build_analysis_agent_image
from agent_libos.images.default_agents.base import build_base_agent_image
from agent_libos.images.default_agents.coding import build_coding_agent_image
from agent_libos.images.default_agents.context_compressor import build_context_compressor_image
from agent_libos.images.default_agents.maintenance import build_maintenance_agent_image
from agent_libos.images.default_agents.operator import build_operator_agent_image
from agent_libos.images.default_agents.research import build_research_agent_image
from agent_libos.images.default_agents.review import build_review_agent_image
from agent_libos.images.default_agents.toolmaker import build_toolmaker_agent_image
from agent_libos.models import AgentImage


def build_default_images(config: AgentLibOSConfig = DEFAULT_CONFIG) -> dict[str, AgentImage]:
    images = [
        build_base_agent_image(config),
        build_coding_agent_image(config),
        build_maintenance_agent_image(config),
        build_research_agent_image(config),
        build_analysis_agent_image(config),
        build_operator_agent_image(config),
        build_toolmaker_agent_image(config),
        build_review_agent_image(config),
        build_context_compressor_image(),
    ]
    if config.runtime.coding_image_id == CURRENT_CODING_IMAGE_ID:
        images.append(build_coding_agent_image(config, image_id=LEGACY_CODING_IMAGE_ID))
    by_id: dict[str, AgentImage] = {}
    for image in images:
        if image.image_id in by_id:
            raise ValueError(f"built-in AgentImage ids must be unique: {image.image_id}")
        by_id[image.image_id] = image
    return by_id


DEFAULT_IMAGES: dict[str, AgentImage] = build_default_images()
