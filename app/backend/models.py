from typing import Literal

from pydantic import BaseModel, Field


ExampleDialogueMode = Literal["solo", "duo"]
ChatMode = Literal["normal", "roleplay"]


class ExampleDialogue(BaseModel):
    mode: ExampleDialogueMode = "duo"
    user: str = ""
    character: str = ""


class Character(BaseModel):
    id: str
    name: str
    appearance: str
    personality: str
    initial_outfit: str = ""
    first_message: str
    example_dialogues: list[ExampleDialogue] = Field(default_factory=list)


class CharacterCreate(BaseModel):
    id: str = Field(..., min_length=1, pattern=r"^[a-z0-9_-]+$")
    name: str = Field(..., min_length=1)
    appearance: str = ""
    personality: str = Field(..., min_length=1)
    initial_outfit: str = ""
    first_message: str = Field(..., min_length=1)
    example_dialogues: list[ExampleDialogue] = Field(default_factory=list)
    # Legacy compatibility input fields.
    appearance_prompt: str = ""
    base_appearance: str = ""
    default_outfit: str = ""
    style_prompt: str = ""
    scenario: str = ""


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str


class ScenarioContext(BaseModel):
    initial_scenario: str = ""
    current_outfit: list[str] = Field(default_factory=list)
    current_position: list[str] = Field(default_factory=list)
    viewer_position: list[str] = Field(default_factory=list)
    scenario_summary: str = ""
    auxiliary_image_tags: list[str] = Field(default_factory=list)
    negative_image_tags: list[str] = Field(default_factory=list)
    character_expression: list[str] = Field(default_factory=list)
    adetailer_face_enabled: bool = True
    adetailer_hands_enabled: bool = False
    user_locked_fields: list[str] = Field(default_factory=list)


class SessionImage(BaseModel):
    id: str
    path: str
    prompt: str = ""
    scene_tags: str = ""
    appearance_tags: str = ""
    created_at: str
    after_message_index: int = 0


SceneActor = Literal["character", "user", "unknown"]
SceneVerb = Literal[
    "remove",
    "wear",
    "put_on",
    "take_off",
    "hold",
    "release",
    "move",
    "sit",
    "stand",
    "kneel",
    "lie",
    "place",
    "give",
    "take",
    "touch",
    "wait",
    "approach",
    "step_back",
    "cross",
    "lift",
    "lower",
    "lean",
    "rest",
    "unknown",
]
SceneCertainty = Literal["requested", "confirmed", "refused", "negated", "unknown"]
SceneSource = Literal["user", "assistant"]


class SceneEntityState(BaseModel):
    position: str = "unknown"
    worn_items: list[str] = Field(default_factory=list)
    held_items: list[str] = Field(default_factory=list)
    nearby_items: list[str] = Field(default_factory=list)
    body_pose_tags: list[str] = Field(default_factory=list)
    contact_tags: list[str] = Field(default_factory=list)


class SceneObjectState(BaseModel):
    name: str
    location: str = "unknown"
    state_tags: list[str] = Field(default_factory=list)


class SceneAction(BaseModel):
    actor: SceneActor = "unknown"
    verb: SceneVerb = "unknown"
    target: str = ""
    destination: str | None = None
    certainty: SceneCertainty = "unknown"
    source: SceneSource = "assistant"


class SceneState(BaseModel):
    character: SceneEntityState = Field(default_factory=SceneEntityState)
    user: SceneEntityState = Field(default_factory=SceneEntityState)
    objects: list[SceneObjectState] = Field(default_factory=list)
    pending_actions: list[SceneAction] = Field(default_factory=list)
    recent_confirmed_actions: list[str] = Field(default_factory=list)
    pending_turns: int = 0


class SessionData(BaseModel):
    character_id: str
    messages: list[ChatMessage] = Field(default_factory=list)
    scenario: ScenarioContext = Field(default_factory=ScenarioContext)
    chat_mode: ChatMode = "roleplay"
    scene_state: SceneState | None = None
    images: list[SessionImage] = Field(default_factory=list)
    updated_at: str


class GeneralTags(BaseModel):
    tags: list[str] = Field(default_factory=list)


class SessionUpdateRequest(BaseModel):
    scenario: ScenarioContext
    chat_mode: ChatMode | None = None


class GeneralTagsUpdateRequest(BaseModel):
    tags: list[str]


class BootstrapResponse(BaseModel):
    characters: list[Character]
    selected_character_id: str | None = None
    session: SessionData | None = None
    general_tags: GeneralTags


class ChatRequest(BaseModel):
    character_id: str
    user_message: str = ""
    messages: list[ChatMessage] = Field(default_factory=list)
    chat_mode: ChatMode | None = None


PresetName = Literal["portrait", "landscape", "portrait_fast", "landscape_fast"]


class GenerateImageRequest(BaseModel):
    character_id: str
    preset: PresetName | str | None = None
    auto: bool = False
    adetailer_face: bool | None = None
    adetailer_hands: bool | None = None
