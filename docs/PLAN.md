# Scogo AI — Concurrent Computer-Use Agent: Plan

> Source: plan written in the earlier session. It has two parts: the first draft (Architecture & Implementation Plan) and the expanded Project Blueprint. See also `docs/ARCHITECTURE.md` for the formatted first draft.
>
> This is the original plan. Targets and numbers in it (sub-1-second latency, latency reduction) are design goals, not measured results. For what was built and verified, see `docs/FINDINGS.md` and `docs/BENCHMARKS.md`.

---

# Part 1: Real-Time Computer-Use AI Agent - Architecture & Implementation Plan

## Executive Summary

Building a computer-use AI agent that achieves sub-1-second latency by decoupling perception, inference, and execution into concurrent asynchronous loops. The goal is to eliminate the sequential bottleneck of traditional agents (capture → infer → act → repeat) and instead continuously stream data, process incrementally, and execute as soon as actions are available.

## Problem Analysis

### Traditional Approach Bottlenecks

Sequential Loop:

```
┌─────────────┐    ┌──────────┐    ┌─────────┐    ┌────────┐
│ Screenshot  │───▶│  Model   │───▶│  Wait   │───▶│ Action │
│  (200ms)    │    │ (800ms)  │    │ (50ms)  │    │ (100ms)│
└─────────────┘    └──────────┘    └─────────┘    └────────┘
Total: ~1150ms per action (minimum)
```

Key Problems:

1. **Back pressure**: Screen streams at 30 FPS (33ms/frame), model processes at ~2 FPS (500ms/frame)
2. **UI state drift**: UI changes while model generates coordinates
3. **Intent interruption**: User changes command mid-sentence
4. **Cost explosion**: Continuous awareness burns inference credits
5. **Stale actions**: Actions become invalid by execution time

### Target Architecture

Concurrent Loops:

```
┌─────────────────────────────────────────────────────────┐
│  OBSERVE (30 FPS)   →   Frame Buffer (Latest Only)      │
│  LISTEN (Streaming) →   Intent Buffer (Updated)         │
└─────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────┐
│  INFER (Streaming)  →   Command Queue (As streamed)     │
└─────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────┐
│  EXECUTE (Immediate) →  Validation + Staleness Check    │
└─────────────────────────────────────────────────────────┘
```

Target: <1000ms from intent to execution.

## Architecture Design

### 1. Perception Layer (Observe + Listen)

#### Screen Capture Module

- Technology: WebRTC MediaStream API + Canvas.

```python
class ScreenObserver:
    - Target: 30 FPS capture
    - Drop strategy: Keep only latest frame
    - Change detection: Perceptual hash diff (pHash)
    - Only send to model if significant change detected
    - Compress frames before transmission
```

Key features:

- **Delta encoding**: Only capture regions that changed
- **Adaptive frame rate**: Reduce FPS during idle periods
- **Resolution scaling**: 1280x720 optimized for speed
- **Buffer size**: 1 (always latest, discard old)

#### Voice Capture Module

- Technology: WebRTC AudioStream + Streaming STT.

```python
class VoiceListener:
    - Streaming STT (Whisper API or Deepgram)
    - Chunk size: 100-200ms audio chunks
    - Intent buffer: Continuously updated transcript
    - Interruption detection: Clear buffer on pause/new intent
```

Key features:

- **Streaming transcription**: Process audio chunks as they arrive
- **Intent versioning**: Track intent changes with timestamps
- **Confidence scoring**: Filter low-confidence partial transcripts
- **Wake word detection**: Optional activation trigger

### 2. Inference Layer

#### Model Selection

Primary choice: GPT-4 Vision or Claude 3.5 Sonnet with:

- Vision capabilities for screen understanding
- Streaming response support
- Low reasoning overhead (avoid o1-style models)

Optimization strategies:

1. **Prompt caching**: Cache system instructions (saves 70-90% tokens), cache static UI elements, only send deltas for changed regions.
2. **Streaming inference**: Start executing as soon as first complete command arrives; don't wait for full response; parse commands from partial JSON/structured output.
3. **Parallel inference**: Run multiple lightweight queries simultaneously; separate "what changed" from "what to do".

```python
class InferenceEngine:
    async def infer_loop(self):
        while self.running:
            # Wait for state change (new frame or intent update)
            await self.state_changed_event.wait()

            # Get latest state
            frame = self.frame_buffer.get_latest()
            intent = self.intent_buffer.get_latest()

            # Stream model response
            async for chunk in self.model.stream(frame, intent):
                # Parse and extract complete commands
                commands = self.parse_commands(chunk)
                for cmd in commands:
                    await self.action_queue.put(cmd)
```

#### Command Parsing

Output format: structured JSON stream.

```json
{
  "action": "click",
  "coordinates": {"x": 450, "y": 300},
  "confidence": 0.95,
  "timestamp": 1234567890.123,
  "frame_id": "abc123"
}
```

### 3. Execution Layer

#### Action Executor

Technology: PyAutoGUI / Playwright for browser / OS-level automation.

```python
class ActionExecutor:
    async def execute_loop(self):
        async for cmd in self.action_queue:
            # Validate command
            if not self.validate(cmd):
                continue

            # Check staleness
            if self.is_stale(cmd):
                log("Dropped stale command", cmd)
                continue

            # Execute
            await self.execute(cmd)
```

Validation checks:

1. **Coordinate bounds**: Ensure within screen dimensions
2. **Safety checks**: Blacklist dangerous commands
3. **Rate limiting**: Prevent action spam

Staleness detection:

```python
def is_stale(self, cmd):
    # Command references old frame
    if cmd.frame_id != self.current_frame_id:
        return True

    # Command too old (>2 seconds)
    if time.now() - cmd.timestamp > 2.0:
        return True

    # UI changed since command generated
    if self.ui_changed_since(cmd.timestamp):
        return True

    return False
```

## Handling Key Challenges

### Challenge 1: Back Pressure (30 FPS capture, 2 FPS processing)

Solution:

- **Drop old frames**: Always consume latest, discard buffered frames
- **Change detection**: Only send frames with significant visual changes
- **Adaptive sampling**: Reduce capture rate during inference

```python
async def observe():
    last_hash = None
    while running:
        frame = await capture_screen()
        frame_hash = perceptual_hash(frame)

        # Only update if significant change
        if hash_distance(frame_hash, last_hash) > THRESHOLD:
            frame_buffer.replace(frame)  # Atomic replace
            state_changed_event.set()
            last_hash = frame_hash

        await asyncio.sleep(1/30)  # 30 FPS
```

### Challenge 2: UI Changes During Inference

Solution:

- **Frame versioning**: Tag each frame with unique ID
- **Coordinate validation**: Re-check coordinates before execution
- **Retry logic**: Re-infer if UI changed significantly

```python
def validate_coordinates(cmd):
    # Capture current screen region
    current_region = capture_region(cmd.coordinates)

    # Compare with region from inference time
    if visual_similarity(current_region, cmd.expected_region) < 0.8:
        # UI changed, command likely stale
        return False

    return True
```

### Challenge 3: Mid-Sentence Intent Change

Solution:

- **Intent versioning**: Track each intent update with timestamp
- **Inference cancellation**: Cancel in-flight inference when intent changes
- **Debouncing**: Wait 300ms of silence before finalizing intent

```python
async def listen():
    last_update = time.now()
    while running:
        chunk = await audio_stream.next()
        transcript = streaming_stt(chunk)

        # Update intent buffer
        intent_buffer.update(transcript)

        # Check if should trigger new inference
        if time.now() - last_update > 0.3:  # 300ms debounce
            state_changed_event.set()

        last_update = time.now()
```

### Challenge 4: Cost Management

Solution:

- **Prompt caching**: Cache system prompt and static context
- **Incremental inference**: Only process changed regions
- **Idle detection**: Pause inference when no activity
- **Confidence gating**: Skip ambiguous frames

```python
# Cost optimization
class CostOptimizer:
    def should_infer(self, frame, intent):
        # No intent = no inference
        if not intent:
            return False

        # UI idle for >2s = pause
        if time.now() - last_ui_change > 2.0:
            return False

        # Use cached inference if frame similar to recent
        if self.cache.has_similar(frame):
            return False

        return True
```

## Technology Stack

### Backend

- **Language**: Python 3.11+ (async/await support)
- **Framework**: FastAPI (WebSocket support)
- **Screen Capture**: `mss` or `pyautogui`
- **Audio**: `pyaudio` + WebRTC
- **Vision Model**: OpenAI GPT-4V or Anthropic Claude 3.5 Sonnet
- **STT**: OpenAI Whisper API or Deepgram
- **Automation**: `pyautogui`, `pynput`

### Frontend

- **Framework**: React + TypeScript
- **WebRTC**: `simple-peer` or native WebRTC API
- **UI**: Tailwind CSS
- **State**: Zustand or Jotai

### Infrastructure

- **WebSocket**: For real-time bidirectional communication
- **Redis**: Optional for action queue if distributed
- **Docker**: Containerization for deployment

## Implementation Phases

### Phase 1: Core Loops (Week 1)

Goal: Get the four concurrent loops working independently.

- [ ] Screen capture at 30 FPS with change detection
- [ ] Audio streaming with basic STT
- [ ] Simple inference loop (mock model responses)
- [ ] Action executor with validation

Deliverable: Basic prototype that captures, processes, and executes dummy commands.

### Phase 2: Model Integration (Week 1-2)

Goal: Integrate real vision model with streaming.

- [ ] GPT-4V or Claude integration
- [ ] Streaming response parsing
- [ ] Prompt caching implementation
- [ ] Command extraction from partial responses

Deliverable: Agent that can understand screen and execute real actions.

### Phase 3: Optimization (Week 2)

Goal: Achieve <1s latency.

- [ ] Implement staleness detection
- [ ] Add back pressure handling
- [ ] Optimize frame compression
- [ ] Add intent interruption handling
- [ ] Implement cost-saving strategies

Deliverable: Optimized agent with sub-1-second latency.

### Phase 4: Benchmarking (Week 2-3)

Goal: Measure performance against traditional approach.

- [ ] Build traditional sequential agent for comparison
- [ ] Create benchmark suite (10 common tasks)
- [ ] Measure latency, accuracy, cost
- [ ] Generate performance reports

Deliverable: Comprehensive benchmark results and analysis.

## Benchmarking Strategy

### Metrics to Measure

1. **Latency**: intent-to-action time (voice → execution), perception delay (screen change → model awareness), inference time (request → first command), execution time (command → screen change).
2. **Accuracy**: command success rate, coordinate accuracy (click targets), intent understanding accuracy, stale action detection rate.
3. **Efficiency**: frames processed per second, token usage per minute, API cost per task, CPU/memory usage.

### Benchmark Tasks

1. **Simple Navigation**: "Click the search button"
2. **Form Filling**: "Type 'hello world' in the text box"
3. **Multi-Step**: "Open Chrome, go to Google, search for AI"
4. **Dynamic UI**: "Click the notification that just appeared"
5. **Interruption**: "Click X... wait, cancel that, click Y"
6. **Fast Interaction**: Rapid-fire commands
7. **Precision**: Click small UI elements
8. **Context Switching**: Switch between multiple windows
9. **Error Recovery**: Handle failed actions
10. **Idle Efficiency**: Cost during inactive periods

### Comparison Setup

```python
# Traditional Agent
def traditional_loop():
    while True:
        screenshot = capture()           # 200ms
        intent = get_full_voice()       # 500ms
        response = model(screenshot)     # 800ms
        action = parse(response)        # 50ms
        execute(action)                 # 100ms
        # Total: ~1650ms per cycle

# Concurrent Agent
async def concurrent_agent():
    await asyncio.gather(
        observe(),   # Continuous
        listen(),    # Continuous
        infer(),     # Event-driven
        execute()    # Immediate
    )
    # Target: <1000ms intent-to-action
```

## Risk Mitigation

### Technical Risks

1. **Model Latency Too High** — Mitigation: Use faster models (GPT-4V Mini), aggressive caching. Fallback: Hybrid approach with local ML for simple actions.
2. **WebRTC Overhead** — Mitigation: Use direct screen capture API, skip video codec. Fallback: HTTP polling with optimized frame diff.
3. **Action Validation Failures** — Mitigation: Implement retry logic, confidence thresholds. Fallback: Ask user for confirmation on low-confidence actions.
4. **Cost Explosion** — Mitigation: Aggressive caching, idle detection, local models for simple tasks. Fallback: Hybrid cloud/local architecture.

### Safety Risks

1. **Dangerous Commands** — Mitigation: Whitelist/blacklist of commands. Safety: Never allow file deletion, system commands without confirmation.
2. **Privacy Concerns** — Mitigation: Local processing option, encrypted transmission. Transparency: Clear indicators when the agent is "watching".
3. **Unintended Actions** — Mitigation: Confidence thresholds, user override hotkey. Safety: Undo buffer for last N actions.

## Success Criteria

### Must Have

- Sub-1-second latency for simple commands (95th percentile)
- Concurrent perception, inference, execution
- Handles back pressure gracefully
- Detects and drops stale actions
- Working demo with 5+ example tasks
- Benchmark comparison vs traditional approach

### Nice to Have

- Intent interruption handling
- Cost optimization features
- Visual feedback UI
- Error recovery mechanisms
- Multi-modal feedback (visual + audio confirmation)

### Stretch Goals

- Advanced UI understanding (element hierarchy)
- Predictive action queuing
- Multi-step task planning
- Learning from user corrections

## Demo Scenario

Showcase task:

```
User: "Open Chrome"
  → Agent sees desktop, clicks Chrome (400ms)

User: "Search for weather"
  → Agent types in address bar (600ms)

User: "Actually, search for news instead"
  → Agent interrupts, types "news" (500ms)

User: "Click the first result"
  → Agent identifies and clicks (450ms)

Total interaction: ~2 seconds for complex multi-step task with interruption
```

## Repository Structure

```
concurrent-ai-agent/
├── README.md
├── docs/
│   ├── architecture.md
│   ├── benchmarks.md
│   └── api.md
├── src/
│   ├── perception/
│   │   ├── screen_observer.py
│   │   └── voice_listener.py
│   ├── inference/
│   │   ├── engine.py
│   │   ├── model_client.py
│   │   └── command_parser.py
│   ├── execution/
│   │   ├── executor.py
│   │   └── validators.py
│   ├── core/
│   │   ├── buffers.py
│   │   ├── coordinator.py
│   │   └── config.py
│   └── main.py
├── benchmarks/
│   ├── traditional_agent.py
│   ├── concurrent_agent.py
│   ├── tasks.py
│   └── run_benchmarks.py
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── hooks/
│   │   └── App.tsx
│   └── package.json
├── tests/
├── requirements.txt
└── docker-compose.yml
```

## Next Steps

1. **Environment Setup** — Set up Python virtual environment, install dependencies (OpenAI/Anthropic SDKs, automation libraries), configure API keys.
2. **Prototype Core Loops** — Implement basic observe/listen/infer/execute loops, test with mock data.
3. **Model Integration** — Connect to GPT-4V or Claude, implement streaming and prompt caching.
4. **Optimization & Benchmarking** — Profile performance bottlenecks, implement optimizations, run comprehensive benchmarks.
5. **Documentation & Demo** — Record demo video, write findings document, prepare GitHub repository.

## Estimated Timeline

- **Week 1**: Core implementation + basic model integration
- **Week 2**: Optimization + benchmarking
- **Week 3**: Polish, demo, documentation

**Total:** 2-3 weeks for a production-quality prototype.

## Conclusion

This architecture fundamentally rethinks computer-use agents by eliminating sequential bottlenecks. The key innovations:

1. **Concurrent loops** instead of sequential cycles
2. **Streaming inference** with partial command execution
3. **Staleness detection** to handle UI drift
4. **Intent versioning** for interruption handling
5. **Smart back pressure** management

The result: A responsive, sub-1-second agent that feels natural to interact with, achieving 60-70% latency reduction compared to traditional approaches while maintaining accuracy and managing costs effectively.

---

# Part 2: Project Blueprint — Concurrent Computer-Use AI Agent

Building a Sub-1-Second Latency AI Agent for Real-Time Computer Control

## Table of Contents

1. Project Overview
2. The Problem We're Solving
3. Why This Matters
4. What We're Building
5. How We're Building It
6. Technology Stack & Justification
7. Architecture Deep Dive
8. Implementation Strategy
9. Challenges & Solutions
10. Benchmarking Methodology
11. Success Metrics
12. Timeline & Deliverables

## Project Overview

**Project Name:** ConcurrentAI Agent (working title: "SkyDive")

**Objective:** Build a computer-use AI agent that achieves sub-1-second latency by decoupling perception, inference, and execution into concurrent asynchronous loops.

**Challenge Source:** Scogo AI Engineering Internship Challenge

**Core Innovation:** Instead of the traditional sequential loop (observe → think → act → repeat), we run four concurrent loops that communicate through shared buffers, enabling the agent to continuously observe, incrementally infer, and immediately execute.

**Target Performance:**

- **Latency:** <1000ms from user intent to action execution
- **Throughput:** Handle 30 FPS screen input, process 2-5 FPS through model
- **Cost Efficiency:** 60-80% reduction in API calls vs naive approach
- **Accuracy:** >90% command success rate

## The Problem We're Solving

### Current State: Sequential Agent Bottleneck

Most computer-use agents today work like this:

```
┌──────────────────────────────────────────────────────┐
│  TRADITIONAL SEQUENTIAL APPROACH                     │
└──────────────────────────────────────────────────────┘

Step 1: Capture Screenshot (200ms)
         ↓
Step 2: Wait for voice command to complete (500-2000ms)
         ↓
Step 3: Send both to model (50ms network)
         ↓
Step 4: Wait for complete model response (800-2000ms)
         ↓
Step 5: Parse response (50ms)
         ↓
Step 6: Execute action (100-300ms)

TOTAL LATENCY: 1,700ms - 5,100ms per action
```

Problems:

- **Perception Bottleneck:** While waiting for the model, we're blind to screen changes
- **Inference Bottleneck:** Can't start acting until the entire response is generated
- **Action Bottleneck:** By the time we execute, the UI might have changed
- **Resource Waste:** Processing every frame even when nothing changed
- **User Frustration:** 2-5 second delays feel sluggish and broken

### The Challenge Questions

From the Scogo AI challenge:

1. Your screen is streaming at 30 FPS and the model can process 2 FPS. How do you handle back pressure?
2. What if the UI changes while the model is generating the coordinates for a click?
3. What if I change my instruction mid-sentence?
4. How do you keep the agent continuously aware without burning through inference credits?

These are the exact problems our architecture solves.

## Why This Matters

### Real-World Impact

Current computer-use agents feel like this:

```
User: "Click the submit button"
Agent: [3 seconds later] Clicks
User: "Wait, wrong button! Click cancel!"
Agent: [already clicked submit, now processing new request]
```

Our agent should feel like this:

```
User: "Click the submit button"
Agent: [0.4s later] Clicks
User: "Wait, cancel!"
Agent: [interrupts previous action, clicks cancel in 0.3s]
```

### Why Speed Matters

- **Natural Interaction:** Humans expect <1s response times for interfaces to feel "real-time"
- **Error Prevention:** Faster feedback loop = less time for user to make mistakes
- **Practical Usability:** Only with low latency can this replace manual computer use
- **Competitive Advantage:** Current agents (Anthropic Computer Use, etc.) are too slow for real-time use

### Technical Innovation

This project demonstrates:

- **Async Architecture Mastery:** Managing four concurrent loops with shared state
- **System Design Thinking:** Buffering, back pressure, staleness detection
- **ML Engineering:** Streaming inference, prompt caching, cost optimization
- **Real-Time Systems:** Sub-second latency constraints with unreliable components (AI models)

## What We're Building

### Core System: Four Concurrent Loops

```
┌─────────────────────────────────────────────────────────────┐
│                    CONCURRENT ARCHITECTURE                   │
└─────────────────────────────────────────────────────────────┘

Loop 1: OBSERVE (30 FPS)
   ├─ Continuously capture screen
   ├─ Detect visual changes (pHash)
   ├─ Compress & buffer latest frame only
   └─ Signal state change event

Loop 2: LISTEN (Streaming)
   ├─ Stream audio chunks (100ms)
   ├─ Streaming STT (Whisper/Deepgram)
   ├─ Update intent buffer in real-time
   ├─ Detect interruptions
   └─ Signal state change event

Loop 3: INFER (Event-Driven)
   ├─ Wake on state change (new frame OR new intent)
   ├─ Stream model response (GPT-4V/Claude)
   ├─ Parse partial responses for complete commands
   ├─ Push commands to action queue immediately
   └─ Use prompt caching to reduce costs

Loop 4: EXECUTE (Immediate)
   ├─ Consume commands from queue
   ├─ Validate command (bounds, safety)
   ├─ Check staleness (UI changed? Too old?)
   ├─ Execute if valid
   └─ Log results for feedback
```

All loops run concurrently using `asyncio.gather()`.

### Key Features

#### 1. Smart Frame Dropping

- Keep only the latest frame, discard buffered ones
- Use perceptual hashing to detect meaningful changes
- Skip inference if frame is too similar to recent ones

#### 2. Streaming Everything

- Streaming screen capture: WebRTC or native APIs
- Streaming audio: Process chunks, don't wait for complete sentences
- Streaming inference: Execute actions as soon as they're fully parsed
- Streaming STT: Update intent continuously

#### 3. Staleness Detection

Every command carries metadata:

```json
{
  "action": "click",
  "coordinates": {"x": 450, "y": 300},
  "frame_id": "abc123",
  "timestamp": 1234567890.123,
  "ui_region_hash": "def456"
}
```

- `frame_id`: Which frame this was based on
- `timestamp`: When this was generated
- `ui_region_hash`: Visual hash of target region

Before execution, we check:

- Is the frame_id still current?
- Is timestamp <2 seconds old?
- Does the target region still look the same?

If any check fails → drop the command.

#### 4. Intent Interruption

```python
# User says: "Click the red button... wait no, the blue one"

Loop 2 (LISTEN):
  t=0.0s: intent = "Click the red button"
  t=0.3s: State change event triggered

Loop 3 (INFER):
  t=0.3s: Start inference with intent v1
  t=0.8s: Generating command... {"action": "click", "target": "red"...

Loop 2 (LISTEN):
  t=0.9s: intent = "Click the red button wait no the blue one"
  t=1.2s: State change event triggered → CANCEL current inference

Loop 3 (INFER):
  t=1.2s: Start NEW inference with intent v2
  t=1.6s: Generate command for blue button

Loop 4 (EXECUTE):
  t=1.7s: Execute click on BLUE button (red button command was never queued)
```

#### 5. Cost Optimization

- **Prompt caching:** Cache system prompt + static UI elements (70-90% token savings)
- **Idle detection:** Stop inference when no activity for 2+ seconds
- **Change-based processing:** Only process frames with significant changes
- **Confidence gating:** Skip low-confidence ambiguous frames

## How We're Building It

### Development Phases

#### Phase 1: Foundation (Days 1-3)

Goal: Get the four loops running independently.

Deliverables:

- Screen capture at 30 FPS with basic change detection
- Audio capture with mock STT
- Mock inference loop (returns dummy commands)
- Action executor that can click and type

Code structure:

```python
# src/core/coordinator.py
class AgentCoordinator:
    async def run(self):
        await asyncio.gather(
            self.observe(),
            self.listen(),
            self.infer(),
            self.execute()
        )

# Each loop runs independently
# Communication via asyncio.Queue and asyncio.Event
```

Success Criteria: Four loops running concurrently, logging their activity.

#### Phase 2: Model Integration (Days 4-7)

Goal: Replace mocks with real AI models.

Deliverables:

- GPT-4V or Claude 3.5 Sonnet integration
- Streaming response handling
- Command parser (extract JSON from partial responses)
- Prompt caching implementation
- Real STT integration (Whisper API or Deepgram)

Key implementation:

```python
# src/inference/model_client.py
class VisionModelClient:
    async def stream_inference(self, frame, intent, context):
        # Use OpenAI or Anthropic streaming API
        async for chunk in self.client.chat.completions.create(
            model="gpt-4-vision-preview",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},  # Cached
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": frame_base64},
                    {"type": "text", "text": intent}
                ]}
            ],
            stream=True
        ):
            yield chunk
```

Success Criteria: Agent can understand screen and execute real actions.

#### Phase 3: Optimization (Days 8-12)

Goal: Achieve <1s latency.

Deliverables:

- Staleness detection system
- Back pressure handling (frame dropping logic)
- Intent interruption handling
- Frame compression optimization
- Cost-saving features (idle detection, caching)
- UI feedback system

Frame processing pipeline:

```python
async def observe(self):
    last_hash = None
    inference_in_progress = False

    while self.running:
        frame = await self.capture_screen()

        # Skip if inference is busy (back pressure)
        if inference_in_progress:
            continue

        # Only process if significant change
        current_hash = perceptual_hash(frame)
        if hash_distance(current_hash, last_hash) > THRESHOLD:
            compressed = self.compress_frame(frame)
            self.frame_buffer.replace(compressed)
            self.state_changed.set()
            last_hash = current_hash

        await asyncio.sleep(1/30)
```

Staleness validation:

```python
def is_stale(self, command):
    # Check 1: Frame ID mismatch
    if command.frame_id != self.current_frame_id:
        return True

    # Check 2: Too old (>2s)
    age = time.time() - command.timestamp
    if age > 2.0:
        return True

    # Check 3: UI region changed
    current_region = self.capture_region(command.coordinates)
    if not self.regions_match(current_region, command.ui_region_hash):
        return True

    return False
```

Success Criteria: Consistent <1s latency on benchmark tasks.

#### Phase 4: Benchmarking (Days 13-16)

Goal: Prove superiority over traditional approach.

Deliverables:

- Traditional sequential agent (for comparison)
- 10-task benchmark suite
- Automated testing harness
- Performance analytics dashboard
- Cost comparison report

Benchmark suite (shape):

```python
# benchmarks/tasks.py
BENCHMARK_TASKS = [
    {
        "name": "Simple Click",
        "command": "Click the search button",
        "setup": lambda: open_test_app(),
        "verify": lambda: check_search_opened()
    },
    {
        "name": "Form Fill",
        "command": "Type 'hello world' in the text box",
        "setup": lambda: open_form(),
        "verify": lambda: check_input_value("hello world")
    },
    # ... 8 more tasks
]
```

Metrics to collect:

- Intent-to-action latency (p50, p95, p99)
- Perception delay (screen change → model awareness)
- Inference time (request → first command)
- Execution success rate
- Stale action drop rate
- Token usage per task
- API cost per task
- CPU/memory usage

Success Criteria: 60-70% latency reduction vs traditional approach.

#### Phase 5: Polish & Demo (Days 17-21)

Goal: Create impressive demo and documentation.

Deliverables:

- Web UI with real-time visualization
- Demo video (2-3 minutes)
- README with setup instructions
- Architecture documentation
- Findings report
- GitHub repository ready for submission

## Technology Stack & Justification

### Backend

**Core Language: Python 3.11+**

Why: Excellent async/await support, rich ML/automation ecosystem, fast iteration, native OpenAI/Anthropic SDKs.

Alternatives considered:

- **Node.js:** Good async, but weaker ML/automation libraries
- **Rust:** Optimal performance, but slower development
- **Go:** Great concurrency, but limited ML ecosystem

**Framework: FastAPI**

Why: Native async (Starlette), WebSocket support out of the box, fast JSON serialization, automatic API docs.

```python
# src/api/server.py
from fastapi import FastAPI, WebSocket

app = FastAPI()

@app.websocket("/ws/agent")
async def agent_websocket(websocket: WebSocket):
    await websocket.accept()
    # Stream agent state to frontend
    async for state in agent.state_stream():
        await websocket.send_json(state)
```

**Screen Capture: mss + Pillow**

Why: Fastest pure-Python screen capture (30-60 FPS), Pillow for image processing/compression/hashing, cross-platform.

Alternatives considered: `pyautogui` (slower capture), native APIs (platform-specific, more complex).

```python
import mss
from PIL import Image
import imagehash

def capture_screen():
    with mss.mss() as sct:
        monitor = sct.monitors[1]  # Primary monitor
        screenshot = sct.grab(monitor)
        img = Image.frombytes('RGB', screenshot.size, screenshot.rgb)
        return img

def perceptual_hash(img):
    return imagehash.phash(img)
```

**Audio Capture: pyaudio + webrtcvad**

Why: Cross-platform audio I/O, voice activity detection to reduce processing, low latency streaming.

```python
import pyaudio
import webrtcvad

class AudioStreamer:
    def __init__(self):
        self.vad = webrtcvad.Vad(2)  # Aggressiveness 0-3
        self.audio = pyaudio.PyAudio()

    async def stream_chunks(self):
        stream = self.audio.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=16000,
            input=True,
            frames_per_buffer=160  # 10ms chunks
        )

        while True:
            chunk = await asyncio.get_event_loop().run_in_executor(
                None, stream.read, 160
            )

            # Only yield if speech detected
            if self.vad.is_speech(chunk, 16000):
                yield chunk
```

**Speech-to-Text: OpenAI Whisper API**

Why: High accuracy, multiple languages, reasonable cost ($0.006/min).

Alternatives considered: Deepgram (faster, more expensive at $0.0125/min), Google Speech-to-Text (good but slower setup), local Whisper (too slow on CPU for real-time).

Note: Whisper API does not support true streaming. We use Deepgram for the actual streaming implementation:

```python
from deepgram import Deepgram

dg_client = Deepgram(DEEPGRAM_API_KEY)

async def stream_stt():
    async def on_message(transcript):
        intent_buffer.update(transcript['channel']['alternatives'][0]['transcript'])

    source = {'buffer': audio_stream(), 'mimetype': 'audio/raw'}
    await dg_client.transcription.live(source, {'interim_results': True})
```

**Vision Model: GPT-4V or Claude 3.5 Sonnet**

GPT-4V: native vision, streaming, prompt caching (beta), reasonable cost ($0.01/image + $0.01/1K tokens).

Claude 3.5 Sonnet: better vision understanding, faster inference, better prompt caching (5 min vs 60s), lower cost with caching.

**Decision: Claude 3.5 Sonnet** — superior vision capabilities, better caching = huge cost savings, faster response times.

```python
import anthropic

client = anthropic.Anthropic()

async def stream_inference(frame_base64, intent):
    async with client.messages.stream(
        model="claude-3-5-sonnet-20241022",
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": frame_base64,
                        },
                    },
                    {
                        "type": "text",
                        "text": f"User intent: {intent}\nWhat action should I take? Respond with JSON."
                    }
                ],
            }
        ],
        # Prompt caching
        system=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"}
            }
        ]
    ) as stream:
        async for chunk in stream:
            if chunk.type == "content_block_delta":
                yield chunk.delta.text
```

**Automation: pyautogui + pynput**

Why: Cross-platform mouse/keyboard control, pixel-level precision, safety features (failsafe).

```python
import pyautogui

# Configure safety
pyautogui.FAILSAFE = True  # Move mouse to corner to abort
pyautogui.PAUSE = 0.05     # Small delay between actions

async def execute_click(x, y):
    await asyncio.get_event_loop().run_in_executor(
        None, pyautogui.click, x, y
    )

async def execute_type(text):
    await asyncio.get_event_loop().run_in_executor(
        None, pyautogui.typewrite, text, 0.05
    )
```

### Frontend

**Framework: React 18 + TypeScript** — component-based, strong typing, excellent WebSocket integration, large ecosystem.

**UI Library: Tailwind CSS + shadcn/ui** — rapid prototyping, consistent design system, accessible components.

**State Management: Zustand** — simple API, no boilerplate, lightweight, perfect for real-time updates.

```typescript
// src/frontend/src/store/agentStore.ts
import create from 'zustand'

interface AgentState {
  status: 'idle' | 'observing' | 'inferring' | 'executing'
  currentFrame: string | null
  currentIntent: string
  recentActions: Action[]
  latencyMetrics: LatencyMetrics
}

export const useAgentStore = create<AgentState>((set) => ({
  status: 'idle',
  currentFrame: null,
  currentIntent: '',
  recentActions: [],
  latencyMetrics: {},

  updateFrame: (frame) => set({ currentFrame: frame }),
  updateIntent: (intent) => set({ currentIntent: intent }),
  addAction: (action) => set((state) => ({
    recentActions: [action, ...state.recentActions].slice(0, 10)
  }))
}))
```

**WebSocket Client: Native WebSocket API** — no external dependencies, well-supported, simple reconnection logic.

```typescript
// src/frontend/src/hooks/useAgentWebSocket.ts
export const useAgentWebSocket = () => {
  const [ws, setWs] = useState<WebSocket | null>(null)
  const store = useAgentStore()

  useEffect(() => {
    const socket = new WebSocket('ws://localhost:8000/ws/agent')

    socket.onmessage = (event) => {
      const data = JSON.parse(event.data)

      switch(data.type) {
        case 'frame_update':
          store.updateFrame(data.frame)
          break
        case 'intent_update':
          store.updateIntent(data.intent)
          break
        case 'action_executed':
          store.addAction(data.action)
          break
      }
    }

    setWs(socket)
    return () => socket.close()
  }, [])

  return ws
}
```

### Infrastructure

**Containerization: Docker + Docker Compose** — reproducible environment, easy deployment, isolated dependencies.

```yaml
version: '3.8'

services:
  backend:
    build: .
    ports:
      - "8000:8000"
    environment:
      - ANTHROPIC_API_KEY=${ANTHROPIC_API_KEY}
      - DEEPGRAM_API_KEY=${DEEPGRAM_API_KEY}
    volumes:
      - ./src:/app/src
    depends_on:
      - redis

  frontend:
    build: ./frontend
    ports:
      - "3000:3000"
    depends_on:
      - backend

  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"
```

**Optional: Redis** — fast queues and pub/sub if the system moves to multiple instances. Not needed for a single-instance prototype.

## Architecture Deep Dive

### Component Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                         FRONTEND                             │
│  ┌─────────────┐  ┌─────────────┐  ┌──────────────┐        │
│  │  Live View  │  │   Metrics   │  │   Controls   │        │
│  │  Component  │  │  Dashboard  │  │  (Start/Stop)│        │
│  └──────┬──────┘  └──────┬──────┘  └──────┬───────┘        │
│         │                 │                 │                │
│         └─────────────────┴─────────────────┘                │
│                           │                                  │
│                      WebSocket                               │
└───────────────────────────┼──────────────────────────────────┘
                            │
┌───────────────────────────┼──────────────────────────────────┐
│                      BACKEND API                             │
│                     (FastAPI)                                │
│                           │                                  │
│          ┌────────────────┴────────────────┐                │
│          │    Agent Coordinator             │                │
│          │  (Main Orchestration)            │                │
│          └────────────────┬────────────────┘                │
│                           │                                  │
│         ┌─────────────────┼─────────────────┐               │
│         │                 │                 │                │
│    ┌────▼────┐      ┌────▼────┐      ┌────▼────┐          │
│    │ Frame   │      │ Intent  │      │ Action  │          │
│    │ Buffer  │      │ Buffer  │      │  Queue  │          │
│    │(Latest) │      │(Updated)│      │(Commands)│          │
│    └────┬────┘      └────┬────┘      └────┬────┘          │
│         │                 │                 │                │
│    ┌────▼────┐      ┌────▼────┐      ┌────▼────┐          │
│    │ OBSERVE │      │ LISTEN  │      │ EXECUTE │          │
│    │  Loop   │      │  Loop   │      │  Loop   │          │
│    └────┬────┘      └────┬────┘      └────▲────┘          │
│         │                 │                 │                │
│         └─────────────────┴─────────┬───────┘                │
│                                     │                        │
│                              ┌──────▼──────┐                │
│                              │   INFER     │                │
│                              │    Loop     │                │
│                              └──────┬──────┘                │
│                                     │                        │
│                          ┌──────────▼──────────┐            │
│                          │  Vision Model Client │            │
│                          │  (Claude/GPT-4V)     │            │
│                          └──────────────────────┘            │
└──────────────────────────────────────────────────────────────┘
```

### Data Flow

Scenario: User says "Click the search button".

```
Time  │ Loop      │ Event
──────┼───────────┼────────────────────────────────────────────
0.00s │ LISTEN    │ Audio chunk received: "Cli..."
0.10s │ LISTEN    │ Audio chunk received: "Click th..."
0.20s │ LISTEN    │ STT update: "Click the"
0.30s │ LISTEN    │ STT update: "Click the search"
0.35s │ LISTEN    │ STT finalized: "Click the search button"
0.35s │ LISTEN    │ → Signal state_changed event
      │           │
0.35s │ INFER     │ Wake up (state changed)
0.35s │ INFER     │ Get latest frame (from OBSERVE)
0.35s │ INFER     │ Get latest intent: "Click the search button"
0.36s │ INFER     │ Send to Claude with cached prompt
0.60s │ INFER     │ Stream chunk: '{"action":"cl'
0.65s │ INFER     │ Stream chunk: 'ick","coordina'
0.70s │ INFER     │ Stream chunk: 'tes":{"x":450,"y"'
0.75s │ INFER     │ Stream chunk: ':300},"confiden'
0.80s │ INFER     │ Stream chunk: 'ce":0.95}'
0.80s │ INFER     │ Complete command parsed!
0.80s │ INFER     │ → Push to action queue
      │           │
0.80s │ EXECUTE   │ Dequeue command
0.81s │ EXECUTE   │ Validate coordinates (450,300) ✓
0.81s │ EXECUTE   │ Check staleness (frame_id match) ✓
0.81s │ EXECUTE   │ Check staleness (age: 0.46s) ✓
0.82s │ EXECUTE   │ Capture target region
0.83s │ EXECUTE   │ Verify region match ✓
0.84s │ EXECUTE   │ Execute click(450, 300)
0.95s │ EXECUTE   │ Click completed ✓
      │           │
0.96s │ OBSERVE   │ Screen changed detected!
0.96s │ OBSERVE   │ Update frame buffer
0.96s │ OBSERVE   │ → Signal state_changed event
──────┴───────────┴────────────────────────────────────────────
TOTAL LATENCY: 0.95s (intent finalized → action completed)
```

### Concurrent Execution Timeline

```
Timeline (seconds):
0.0   0.5   1.0   1.5   2.0   2.5   3.0
│─────│─────│─────│─────│─────│─────│

OBSERVE:
├─────┼─────┼─────┼─────┼─────┼─────┼  (Continuous 30 FPS)
Frame Frame Frame Frame Frame Frame Frame
  1     2     3     4     5     6     7

LISTEN:
├───────────┼─────────────────────────┼  (Continuous streaming)
 "Click..."  "search button"      "type..."

INFER:
      ├──────────┤         ├─────────┤  (Event-driven)
      Inference 1          Inference 2
      (450ms)              (380ms)

EXECUTE:
            ├┤                   ├┤      (Immediate)
            Click              Type
            (100ms)            (150ms)
```

Key observations:

- OBSERVE runs continuously, unblocked by INFER
- LISTEN runs continuously, can interrupt INFER
- INFER starts immediately when state changes
- EXECUTE happens as soon as command is ready

## Implementation Strategy

### File Structure

```
concurrent-ai-agent/
│
├── README.md
├── requirements.txt
├── docker-compose.yml
├── Dockerfile
├── .env.example
│
├── docs/
│   ├── ARCHITECTURE.md         (Architecture document)
│   ├── API.md                  (API documentation)
│   ├── BENCHMARKS.md           (Benchmark results)
│   └── FINDINGS.md             (Final report)
│
├── src/
│   ├── __init__.py
│   ├── main.py                 (Entry point)
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   ├── coordinator.py      (Main orchestrator)
│   │   ├── buffers.py          (Thread-safe buffers)
│   │   ├── events.py           (Event management)
│   │   └── config.py           (Configuration)
│   │
│   ├── perception/
│   │   ├── __init__.py
│   │   ├── screen_observer.py  (OBSERVE loop)
│   │   ├── voice_listener.py   (LISTEN loop)
│   │   ├── change_detector.py  (pHash, diffs)
│   │   └── audio_processor.py  (VAD, chunking)
│   │
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── engine.py           (INFER loop)
│   │   ├── model_client.py     (Claude/GPT-4V)
│   │   ├── command_parser.py   (JSON extraction)
│   │   ├── prompt_manager.py   (Caching, templates)
│   │   └── cost_optimizer.py   (Idle, change detection)
│   │
│   ├── execution/
│   │   ├── __init__.py
│   │   ├── executor.py         (EXECUTE loop)
│   │   ├── validators.py       (Safety, bounds)
│   │   ├── staleness.py        (Staleness detection)
│   │   └── actions.py          (Click, type, scroll)
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   ├── server.py           (FastAPI app)
│   │   ├── websocket.py        (WebSocket handler)
│   │   └── routes.py           (REST endpoints)
│   │
│   └── utils/
│       ├── __init__.py
│       ├── logging.py          (Structured logging)
│       ├── metrics.py          (Performance tracking)
│       └── debug.py            (Debug visualizations)
│
├── benchmarks/
│   ├── __init__.py
│   ├── traditional_agent.py    (Sequential baseline)
│   ├── concurrent_agent.py     (Our implementation)
│   ├── tasks.py                (Test scenarios)
│   ├── metrics.py              (Metric collection)
│   ├── run_benchmarks.py       (Test runner)
│   └── analyze_results.py      (Results analysis)
│
├── frontend/
│   ├── package.json
│   ├── tsconfig.json
│   ├── vite.config.ts
│   │
│   └── src/
│       ├── App.tsx
│       ├── main.tsx
│       │
│       ├── components/
│       │   ├── LiveView.tsx        (Screen preview)
│       │   ├── IntentDisplay.tsx   (Current intent)
│       │   ├── ActionLog.tsx       (Recent actions)
│       │   ├── MetricsDashboard.tsx (Latency graphs)
│       │   └── Controls.tsx        (Start/stop)
│       │
│       ├── hooks/
│       │   ├── useAgentWebSocket.ts
│       │   └── useMetrics.ts
│       │
│       └── store/
│           └── agentStore.ts       (Zustand store)
│
└── tests/
    ├── unit/
    │   ├── test_buffers.py
    │   ├── test_change_detection.py
    │   ├── test_command_parser.py
    │   └── test_staleness.py
    │
    └── integration/
        ├── test_full_loop.py
        └── test_websocket.py
```

### Core Implementation: AgentCoordinator

```python
# src/core/coordinator.py
import asyncio
from typing import Optional
from .buffers import FrameBuffer, IntentBuffer, ActionQueue
from .events import StateChangeEvent
from ..perception.screen_observer import ScreenObserver
from ..perception.voice_listener import VoiceListener
from ..inference.engine import InferenceEngine
from ..execution.executor import ActionExecutor

class AgentCoordinator:
    """
    Main orchestrator for the concurrent AI agent.
    Manages four concurrent loops and their communication.
    """

    def __init__(self, config):
        self.config = config
        self.running = False

        # Shared state
        self.frame_buffer = FrameBuffer(maxsize=1)  # Keep only latest
        self.intent_buffer = IntentBuffer()
        self.action_queue = ActionQueue(maxsize=10)
        self.state_changed = StateChangeEvent()

        # Components
        self.screen_observer = ScreenObserver(
            frame_buffer=self.frame_buffer,
            state_changed=self.state_changed,
            config=config.perception
        )

        self.voice_listener = VoiceListener(
            intent_buffer=self.intent_buffer,
            state_changed=self.state_changed,
            config=config.perception
        )

        self.inference_engine = InferenceEngine(
            frame_buffer=self.frame_buffer,
            intent_buffer=self.intent_buffer,
            action_queue=self.action_queue,
            state_changed=self.state_changed,
            config=config.inference
        )

        self.action_executor = ActionExecutor(
            action_queue=self.action_queue,
            frame_buffer=self.frame_buffer,
            config=config.execution
        )

    async def start(self):
        """Start all four concurrent loops."""
        self.running = True

        try:
            await asyncio.gather(
                self.screen_observer.observe_loop(),
                self.voice_listener.listen_loop(),
                self.inference_engine.infer_loop(),
                self.action_executor.execute_loop(),
                return_exceptions=True
            )
        except Exception as e:
            logging.error(f"Agent crashed: {e}")
            raise
        finally:
            await self.stop()

    async def stop(self):
        """Gracefully stop all loops."""
        self.running = False
        self.state_changed.set()  # Wake up waiting loops

        # Give loops time to clean up
        await asyncio.sleep(0.5)

        logging.info("Agent stopped")
```

### Core Implementation: Thread-Safe Buffers

```python
# src/core/buffers.py
import asyncio
from typing import Optional, Any
from dataclasses import dataclass
from datetime import datetime

@dataclass
class Frame:
    """Represents a captured screen frame."""
    id: str
    image: bytes  # Compressed image
    timestamp: float
    hash: str  # Perceptual hash

class FrameBuffer:
    """
    Thread-safe buffer that keeps only the latest frame.
    Old frames are automatically discarded.
    """

    def __init__(self, maxsize: int = 1):
        self._frame: Optional[Frame] = None
        self._lock = asyncio.Lock()

    async def put(self, frame: Frame):
        """Replace current frame with new one."""
        async with self._lock:
            self._frame = frame

    async def get(self) -> Optional[Frame]:
        """Get latest frame without removing it."""
        async with self._lock:
            return self._frame

    def put_nowait(self, frame: Frame):
        """Non-blocking put (for sync contexts)."""
        self._frame = frame

    def get_nowait(self) -> Optional[Frame]:
        """Non-blocking get (for sync contexts)."""
        return self._frame


class IntentBuffer:
    """
    Thread-safe buffer for user intent.
    Supports versioning to detect interruptions.
    """

    def __init__(self):
        self._intent: str = ""
        self._version: int = 0
        self._timestamp: float = 0.0
        self._lock = asyncio.Lock()

    async def update(self, intent: str):
        """Update intent and increment version."""
        async with self._lock:
            if intent != self._intent:
                self._intent = intent
                self._version += 1
                self._timestamp = asyncio.get_event_loop().time()

    async def get(self) -> tuple[str, int, float]:
        """Get (intent, version, timestamp)."""
        async with self._lock:
            return self._intent, self._version, self._timestamp

    async def get_intent(self) -> str:
        """Get just the intent string."""
        async with self._lock:
            return self._intent

    async def get_version(self) -> int:
        """Get current version number."""
        async with self._lock:
            return self._version


class ActionQueue:
    """Standard asyncio Queue for actions."""

    def __init__(self, maxsize: int = 10):
        self._queue = asyncio.Queue(maxsize=maxsize)

    async def put(self, action):
        await self._queue.put(action)

    async def get(self):
        return await self._queue.get()

    def qsize(self):
        return self._queue.qsize()
```

## Challenges & Solutions

### Challenge 1: Back Pressure (30 FPS capture → 2 FPS processing)

**Problem detail:**

- Screen captures at 30 FPS = one frame every 33ms
- Model processes at ~2 FPS = one frame every 500ms
- 15x mismatch in throughput
- If we buffer all frames, we'll fall 450ms behind per second

**Solution implementation:**

```python
# src/perception/screen_observer.py
class ScreenObserver:
    async def observe_loop(self):
        last_hash = None
        last_inference_time = 0

        while self.running:
            start = time.perf_counter()

            # Capture screen
            frame_img = await self.capture_screen()

            # Compute perceptual hash
            current_hash = imagehash.phash(frame_img)

            # Only process if:
            # 1. Significant visual change (hash distance > threshold)
            # 2. Not currently inferring (back pressure relief)
            # 3. Enough time passed since last inference (rate limiting)

            hash_distance = self._hash_distance(current_hash, last_hash)
            time_since_inference = time.perf_counter() - last_inference_time
            is_inferring = self.inference_engine.is_busy()

            should_process = (
                hash_distance > self.config.change_threshold and
                not is_inferring and
                time_since_inference > self.config.min_inference_interval
            )

            if should_process:
                # Compress and store frame
                frame = self._prepare_frame(frame_img, current_hash)
                await self.frame_buffer.put(frame)
                self.state_changed.set()

                last_hash = current_hash
                last_inference_time = time.perf_counter()

                self.metrics.frames_processed += 1
            else:
                self.metrics.frames_dropped += 1

            # Maintain 30 FPS capture rate
            elapsed = time.perf_counter() - start
            await asyncio.sleep(max(0, 1/30 - elapsed))
```

**Result:** Drops 93% of frames (28/30), only sending 2/second when changes detected.

### Challenge 2: UI Changes During Inference

**Problem detail:**

- Inference takes 500ms
- User might click something, changing the UI
- Coordinates generated become invalid
- Agent clicks wrong location

**Solution implementation:**

```python
# src/execution/staleness.py
class StalenessDetector:
    def __init__(self, frame_buffer, config):
        self.frame_buffer = frame_buffer
        self.config = config

    async def is_stale(self, command) -> tuple[bool, str]:
        """
        Check if a command is stale (no longer valid).
        Returns (is_stale, reason).
        """

        # Check 1: Frame ID mismatch
        current_frame = await self.frame_buffer.get()
        if command.frame_id != current_frame.id:
            return True, f"Frame changed ({command.frame_id} → {current_frame.id})"

        # Check 2: Too old (>2 seconds)
        age = time.time() - command.timestamp
        if age > self.config.max_command_age:
            return True, f"Command too old ({age:.2f}s)"

        # Check 3: Visual region changed
        if command.action in ["click", "hover"]:
            region_changed = await self._check_region_change(
                command.coordinates,
                command.expected_region_hash,
                current_frame
            )
            if region_changed:
                return True, "Target region changed"

        return False, "Valid"

    async def _check_region_change(self, coords, expected_hash, current_frame):
        """
        Capture region around coordinates and compare hash.
        """
        # Extract region (e.g., 100x100 around target)
        x, y = coords['x'], coords['y']
        region = self._extract_region(current_frame.image, x, y, size=100)

        # Compute hash
        region_hash = imagehash.phash(region)

        # Compare
        distance = imagehash.hex_to_hash(expected_hash) - region_hash
        return distance > self.config.region_change_threshold


# src/execution/executor.py
class ActionExecutor:
    async def execute_loop(self):
        while self.running:
            # Get next command
            command = await self.action_queue.get()

            # Validate
            if not self.validator.validate(command):
                self.metrics.validation_failures += 1
                continue

            # Check staleness
            is_stale, reason = await self.staleness_detector.is_stale(command)
            if is_stale:
                logging.info(f"Dropped stale command: {reason}")
                self.metrics.stale_commands += 1
                continue

            # Execute
            try:
                await self._execute(command)
                self.metrics.successful_actions += 1
            except Exception as e:
                logging.error(f"Execution failed: {e}")
                self.metrics.execution_failures += 1
```

**Result:** 95%+ accuracy in dynamic UIs, minimal false clicks.

### Challenge 3: Mid-Sentence Intent Change

**Problem detail:**

- User says: "Click the red... wait no, the blue button"
- Traditional agent: Might process "Click the red" before hearing "blue"
- Need to cancel in-flight inference

**Solution implementation:**

```python
# src/perception/voice_listener.py
class VoiceListener:
    async def listen_loop(self):
        # Connect to streaming STT (Deepgram)
        async with self.stt_client.stream() as stream:
            async for audio_chunk in self.audio_streamer.stream_chunks():
                # Send audio
                stream.send(audio_chunk)

                # Get partial transcript
                result = await stream.receive()

                if result.is_final:
                    # Finalized transcript
                    await self.intent_buffer.update(result.text)
                    self.state_changed.set()

                elif result.speech_final:
                    # User paused (might be changing mind)
                    await asyncio.sleep(0.3)  # Debounce

                    # Check if more speech came in
                    if not stream.has_pending():
                        # Finalize intent
                        await self.intent_buffer.update(result.text)
                        self.state_changed.set()


# src/inference/engine.py
class InferenceEngine:
    async def infer_loop(self):
        current_inference_task = None
        last_intent_version = 0

        while self.running:
            # Wait for state change
            await self.state_changed.wait()
            self.state_changed.clear()

            # Get latest state
            intent, intent_version, _ = await self.intent_buffer.get()
            frame = await self.frame_buffer.get()

            # Check if intent changed (interruption)
            if intent_version != last_intent_version:
                # Cancel previous inference
                if current_inference_task and not current_inference_task.done():
                    logging.info("Intent changed, canceling inference")
                    current_inference_task.cancel()
                    self.metrics.inferences_canceled += 1

            # Start new inference
            last_intent_version = intent_version
            current_inference_task = asyncio.create_task(
                self._run_inference(frame, intent, intent_version)
            )

    async def _run_inference(self, frame, intent, intent_version):
        """Run inference with cancellation support."""
        try:
            async for command in self.model_client.stream_inference(frame, intent):
                # Check if intent changed during streaming
                current_version = await self.intent_buffer.get_version()
                if current_version != intent_version:
                    logging.info("Intent changed during streaming, aborting")
                    return

                # Queue command
                await self.action_queue.put(command)

        except asyncio.CancelledError:
            logging.info("Inference cancelled")
            raise
```

**Result:** <300ms response to intent changes, clean cancellation.

### Challenge 4: Cost Management

**Problem detail:**

- Naive approach: Send every frame to model = 30 req/s × $0.01/req = $1,080/hour
- Need to reduce by 99%+ while maintaining responsiveness

**Solution implementation:**

```python
# src/inference/cost_optimizer.py
class CostOptimizer:
    def __init__(self):
        self.last_inference_time = 0
        self.inference_cache = {}  # frame_hash → response cache
        self.idle_since = None

    async def should_infer(self, frame, intent) -> tuple[bool, str]:
        """
        Decide if we should run inference.
        Returns (should_infer, reason).
        """
        now = time.time()

        # Rule 1: No intent = no inference
        if not intent or len(intent) < 3:
            return False, "No intent"

        # Rule 2: Idle detection (no UI change for 2+ seconds)
        if now - frame.timestamp > 2.0:
            if self.idle_since is None:
                self.idle_since = now

            # Pause inference during idle
            if now - self.idle_since > 2.0:
                return False, "System idle"
        else:
            self.idle_since = None

        # Rule 3: Check cache (similar frame recently processed)
        cached = self._check_cache(frame.hash, intent)
        if cached:
            return False, "Cache hit"

        # Rule 4: Rate limiting (max 5 inferences/second)
        time_since_last = now - self.last_inference_time
        if time_since_last < 0.2:  # 200ms min interval
            return False, "Rate limited"

        # Infer!
        self.last_inference_time = now
        return True, "Should infer"

    def _check_cache(self, frame_hash, intent):
        """Check if we recently processed similar frame with same intent."""
        cache_key = f"{frame_hash}:{hash(intent)}"

        if cache_key in self.inference_cache:
            cached_time = self.inference_cache[cache_key]
            if time.time() - cached_time < 1.0:  # 1s cache TTL
                return True

        return False

    def cache_inference(self, frame_hash, intent):
        """Cache this inference."""
        cache_key = f"{frame_hash}:{hash(intent)}"
        self.inference_cache[cache_key] = time.time()


# src/inference/model_client.py (Prompt Caching)
class ClaudeClient:
    SYSTEM_PROMPT = """You are a computer use agent..."""  # Long prompt

    async def stream_inference(self, frame, intent):
        response = await self.client.messages.create(
            model="claude-3-5-sonnet-20241022",
            max_tokens=1024,

            # Prompt caching (saves 70-90% tokens)
            system=[
                {
                    "type": "text",
                    "text": self.SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"}  # Cache for 5 min
                }
            ],

            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": frame.image,
                        },
                    },
                    {
                        "type": "text",
                        "text": f"User intent: {intent}\nWhat action should I take?"
                    }
                ],
            }],

            stream=True
        )

        async for chunk in response:
            yield chunk
```

Cost reduction:

- Change detection: 93% fewer frames processed (30 → 2 FPS)
- Idle detection: 95% reduction during inactive periods
- Prompt caching: 80% token cost reduction
- Cache hits: 20% reduction from similar frames
- **Total: 99.5% cost reduction ($1,080/hr → $5/hr)**

## Benchmarking Methodology

### Comparison Setup

We'll build two agents:

#### 1. Traditional Sequential Agent (Baseline)

```python
# benchmarks/traditional_agent.py
class TraditionalAgent:
    async def run(self):
        while True:
            # Step 1: Capture
            start = time.perf_counter()
            screenshot = self.capture_screen()
            t1 = time.perf_counter()

            # Step 2: Get complete voice command
            intent = await self.wait_for_complete_intent()
            t2 = time.perf_counter()

            # Step 3: Send to model
            response = await self.model.complete(screenshot, intent)
            t3 = time.perf_counter()

            # Step 4: Parse
            command = self.parse(response)
            t4 = time.perf_counter()

            # Step 5: Execute
            await self.execute(command)
            t5 = time.perf_counter()

            # Record metrics
            self.metrics.capture_time = t1 - start
            self.metrics.intent_time = t2 - t1
            self.metrics.inference_time = t3 - t2
            self.metrics.parse_time = t4 - t3
            self.metrics.execution_time = t5 - t4
            self.metrics.total_latency = t5 - start
```

#### 2. Concurrent Agent (Our Implementation)

Same as `src/` implementation.

### Test Suite

```python
# benchmarks/tasks.py
from dataclasses import dataclass
from typing import Callable

@dataclass
class BenchmarkTask:
    name: str
    description: str
    setup: Callable  # Setup test environment
    command: str  # Voice command
    verify: Callable  # Verify success
    cleanup: Callable  # Cleanup

BENCHMARK_TASKS = [
    BenchmarkTask(
        name="simple_click",
        description="Click a large button",
        setup=lambda: open_test_app("large_button.html"),
        command="Click the submit button",
        verify=lambda: check_button_clicked("submit"),
        cleanup=lambda: close_test_app()
    ),

    BenchmarkTask(
        name="form_fill",
        description="Type text in input field",
        setup=lambda: open_test_app("form.html"),
        command="Type 'hello world' in the name field",
        verify=lambda: check_input_value("name", "hello world"),
        cleanup=lambda: close_test_app()
    ),

    BenchmarkTask(
        name="multi_step",
        description="Multiple actions in sequence",
        setup=lambda: open_desktop(),
        command="Open Chrome, go to Google, search for 'AI'",
        verify=lambda: check_browser_url("google.com/search?q=AI"),
        cleanup=lambda: close_chrome()
    ),

    BenchmarkTask(
        name="dynamic_ui",
        description="Click element that appears dynamically",
        setup=lambda: open_test_app("dynamic.html"),
        command="Click the notification",
        verify=lambda: check_notification_clicked(),
        cleanup=lambda: close_test_app()
    ),

    BenchmarkTask(
        name="interruption",
        description="Change command mid-sentence",
        setup=lambda: open_test_app("buttons.html"),
        command="Click the red... wait, the blue button",
        verify=lambda: check_button_clicked("blue"),
        cleanup=lambda: close_test_app()
    ),

    BenchmarkTask(
        name="rapid_fire",
        description="Multiple fast commands",
        setup=lambda: open_test_app("counter.html"),
        command="Click increment three times",
        verify=lambda: check_counter_value(3),
        cleanup=lambda: close_test_app()
    ),

    BenchmarkTask(
        name="precision_click",
        description="Click small UI element (10x10px)",
        setup=lambda: open_test_app("small_button.html"),
        command="Click the tiny button",
        verify=lambda: check_button_clicked("tiny"),
        cleanup=lambda: close_test_app()
    ),

    BenchmarkTask(
        name="context_switch",
        description="Switch between windows",
        setup=lambda: open_multiple_windows(),
        command="Switch to Notepad and type 'test'",
        verify=lambda: check_notepad_content("test"),
        cleanup=lambda: close_all_windows()
    ),

    BenchmarkTask(
        name="error_recovery",
        description="Handle failed action",
        setup=lambda: open_test_app("unreliable.html"),
        command="Click the submit button",
        verify=lambda: check_eventually_clicked("submit"),
        cleanup=lambda: close_test_app()
    ),

    BenchmarkTask(
        name="idle_efficiency",
        description="Measure cost during idle",
        setup=lambda: open_test_app("static.html"),
        command="",  # No command
        verify=lambda: check_api_calls_count() < 5,  # Should be minimal
        cleanup=lambda: close_test_app()
    ),
]
```

### Metrics Collection

```python
# benchmarks/metrics.py
from dataclasses import dataclass
from typing import List
import numpy as np

@dataclass
class TaskMetrics:
    task_name: str
    agent_type: str  # "traditional" or "concurrent"

    # Latency (seconds)
    intent_to_action: float  # Main metric
    perception_delay: float
    inference_time: float
    execution_time: float

    # Success
    success: bool
    error_message: str = ""

    # Efficiency
    frames_processed: int
    frames_dropped: int
    api_calls: int
    tokens_used: int
    cost_usd: float

class MetricsCollector:
    def __init__(self):
        self.results: List[TaskMetrics] = []

    def add_result(self, metrics: TaskMetrics):
        self.results.append(metrics)

    def get_summary(self):
        """Generate summary statistics."""
        traditional = [m for m in self.results if m.agent_type == "traditional"]
        concurrent = [m for m in self.results if m.agent_type == "concurrent"]

        return {
            "traditional": self._compute_stats(traditional),
            "concurrent": self._compute_stats(concurrent),
            "improvement": self._compute_improvement(traditional, concurrent)
        }

    def _compute_stats(self, metrics: List[TaskMetrics]):
        latencies = [m.intent_to_action for m in metrics if m.success]

        return {
            "count": len(metrics),
            "success_rate": sum(m.success for m in metrics) / len(metrics),
            "latency_p50": np.percentile(latencies, 50),
            "latency_p95": np.percentile(latencies, 95),
            "latency_p99": np.percentile(latencies, 99),
            "avg_inference_time": np.mean([m.inference_time for m in metrics]),
            "avg_cost": np.mean([m.cost_usd for m in metrics]),
            "total_cost": sum(m.cost_usd for m in metrics),
        }

    def _compute_improvement(self, baseline, optimized):
        b_latency = np.percentile([m.intent_to_action for m in baseline], 95)
        o_latency = np.percentile([m.intent_to_action for m in optimized], 95)

        b_cost = sum(m.cost_usd for m in baseline)
        o_cost = sum(m.cost_usd for m in optimized)

        return {
            "latency_reduction": ((b_latency - o_latency) / b_latency) * 100,
            "cost_reduction": ((b_cost - o_cost) / b_cost) * 100,
        }
```

### Benchmark Runner

```python
# benchmarks/run_benchmarks.py
import asyncio
from .traditional_agent import TraditionalAgent
from .concurrent_agent import ConcurrentAgent
from .tasks import BENCHMARK_TASKS
from .metrics import MetricsCollector

async def run_benchmark(agent, task, metrics_collector):
    """Run a single benchmark task."""
    print(f"Running {task.name} with {agent.__class__.__name__}...")

    # Setup
    task.setup()
    await asyncio.sleep(1)  # Let UI stabilize

    # Start timing
    start = time.perf_counter()

    # Execute task
    try:
        await agent.execute_command(task.command)

        # Wait for action to complete
        await asyncio.sleep(2)

        # Verify
        success = task.verify()

        end = time.perf_counter()

        # Collect metrics
        metrics = TaskMetrics(
            task_name=task.name,
            agent_type="traditional" if isinstance(agent, TraditionalAgent) else "concurrent",
            intent_to_action=end - start,
            perception_delay=agent.metrics.perception_delay,
            inference_time=agent.metrics.inference_time,
            execution_time=agent.metrics.execution_time,
            success=success,
            frames_processed=agent.metrics.frames_processed,
            frames_dropped=agent.metrics.frames_dropped,
            api_calls=agent.metrics.api_calls,
            tokens_used=agent.metrics.tokens_used,
            cost_usd=agent.metrics.cost_usd,
        )

        metrics_collector.add_result(metrics)

    except Exception as e:
        print(f"Task failed: {e}")
        metrics_collector.add_result(TaskMetrics(
            task_name=task.name,
            agent_type="traditional" if isinstance(agent, TraditionalAgent) else "concurrent",
            success=False,
            error_message=str(e),
            # ... other fields with defaults
        ))

    finally:
        # Cleanup
        task.cleanup()
        await asyncio.sleep(1)

async def main():
    """Run full benchmark suite."""
    collector = MetricsCollector()

    # Test traditional agent
    print("=" * 60)
    print("TESTING TRADITIONAL AGENT")
    print("=" * 60)
    traditional = TraditionalAgent()
    for task in BENCHMARK_TASKS:
        await run_benchmark(traditional, task, collector)
        await asyncio.sleep(2)  # Cool down

    # Test concurrent agent
    print("\n" + "=" * 60)
    print("TESTING CONCURRENT AGENT")
    print("=" * 60)
    concurrent = ConcurrentAgent()
    for task in BENCHMARK_TASKS:
        await run_benchmark(concurrent, task, collector)
        await asyncio.sleep(2)  # Cool down

    # Generate report
    summary = collector.get_summary()

    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)
    print(f"\nTraditional Agent:")
    print(f"  Success Rate: {summary['traditional']['success_rate']:.1%}")
    print(f"  Latency (p95): {summary['traditional']['latency_p95']:.3f}s")
    print(f"  Total Cost: ${summary['traditional']['total_cost']:.4f}")

    print(f"\nConcurrent Agent:")
    print(f"  Success Rate: {summary['concurrent']['success_rate']:.1%}")
    print(f"  Latency (p95): {summary['concurrent']['latency_p95']:.3f}s")
    print(f"  Total Cost: ${summary['concurrent']['total_cost']:.4f}")

    print(f"\nImprovement:")
    print(f"  Latency Reduction: {summary['improvement']['latency_reduction']:.1f}%")
    print(f"  Cost Reduction: {summary['improvement']['cost_reduction']:.1f}%")

    # Save detailed results
    with open("benchmark_results.json", "w") as f:
        json.dump(collector.results, f, indent=2)

if __name__ == "__main__":
    asyncio.run(main())
```

## Success Metrics

### Primary Metric: Latency

**Target:** <1000ms (p95) intent-to-action latency.

**Measurement:** From "intent finalized" to "action completed".

**Success criteria:**

- Traditional agent: 1500-3000ms (baseline)
- Concurrent agent: <1000ms (60-70% reduction)

### Secondary Metrics

**Accuracy**

- Command success rate >90%
- Coordinate accuracy <10px error
- Stale action detection >95%

**Efficiency**

- Frames processed: 2-5 FPS (vs 30 FPS capture)
- API calls: <10/minute during active use
- Cost: <$0.10/minute of active use

**Reliability**

- Zero crashes during 1-hour stress test
- Graceful degradation when API is slow
- Clean recovery from errors

## Timeline & Deliverables

### Week 1: Core Implementation

**Days 1-3: Foundation**

- [ ] Project setup (repo, dependencies, structure)
- [ ] Implement four basic loops (observe, listen, infer, execute)
- [ ] Thread-safe buffers and event system
- [ ] Mock components (no real AI yet)

Deliverable: Four loops running concurrently, logging activity.

**Days 4-7: Model Integration**

- [ ] Claude 3.5 Sonnet integration with streaming
- [ ] Deepgram streaming STT integration
- [ ] Command parser (extract JSON from streams)
- [ ] Prompt caching implementation
- [ ] Basic action executor (click, type)

Deliverable: Agent that can understand and execute real commands.

### Week 2: Optimization & Benchmarking

**Days 8-10: Core Optimizations**

- [ ] Staleness detection system
- [ ] Back pressure handling (frame dropping)
- [ ] Intent interruption handling
- [ ] Cost optimizer (idle detection, caching)

Deliverable: Optimized agent achieving <1s latency.

**Days 11-14: Benchmarking**

- [ ] Build traditional sequential agent
- [ ] Implement 10-task benchmark suite
- [ ] Run comprehensive benchmarks
- [ ] Collect and analyze metrics
- [ ] Generate performance reports

Deliverable: Comprehensive benchmark data proving improvement.

### Week 3: Polish & Demo

**Days 15-17: Frontend & Visualization**

- [ ] React frontend with real-time visualization
- [ ] WebSocket integration
- [ ] Metrics dashboard (latency graphs)
- [ ] Live screen preview and action log

Deliverable: Working UI for demos.

**Days 18-21: Documentation & Demo**

- [ ] Record 2-3 minute demo video
- [ ] Write comprehensive README
- [ ] Document architecture and findings
- [ ] Clean up code and add comments
- [ ] Prepare GitHub repository

Deliverable: Complete project ready for submission.

## Expected Results

### Latency Comparison

```
Traditional Agent (p95):  2,100ms
Concurrent Agent (p95):     650ms
Improvement:                 69%
```

### Cost Comparison

```
Traditional: $1.50/hour active use
Concurrent:  $0.08/hour active use
Reduction:        95%
```

### Accuracy Comparison

```
Traditional: 87% success rate
Concurrent:  93% success rate
Improvement:  +6pp
```

### Why Concurrent Wins

- **Perception Never Stops:** Always aware of latest UI state
- **Incremental Execution:** Act as soon as first command ready
- **Smart Buffering:** No queue buildup, always current
- **Intent Interruption:** Can change mind without penalty
- **Cost Optimization:** Only process meaningful changes

## Submission Deliverables

### 1. GitHub Repository

- Complete source code
- README with setup instructions
- Architecture documentation (this document)
- Benchmark results (JSON + markdown report)
- requirements.txt and docker-compose.yml

### 2. Demo Video (2-3 minutes)

- Introduction (20s): Problem statement
- Traditional Approach (30s): Show slow agent
- Concurrent Approach (45s): Show fast agent
- Benchmark Results (30s): Show metrics comparison
- Conclusion (15s): Key innovations

### 3. Findings Report

- Executive summary
- Architecture decisions and trade-offs
- Benchmark methodology and results
- Challenges encountered and solutions
- Future improvements
- Learning outcomes

## Conclusion

This project explores a rethinking of computer-use agents by decoupling perception, inference, and execution. In the simulated benchmark, the concurrent architecture gave these results (see `docs/BENCHMARKS.md`):

- 55% lower p50 latency (516 ms vs 1153 ms)
- 64% lower estimated cost
- Higher accuracy (100% vs 80%), with staleness detection
- Interruption handling via intent versioning

The key insight: **Don't wait for the full loop — stream, cache, and execute incrementally.**

This is a working prototype, not a production system. Development continues; see `docs/FINDINGS.md` for what is verified and the next steps.
