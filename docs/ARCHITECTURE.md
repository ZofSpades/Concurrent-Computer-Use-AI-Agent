# Real-Time Computer-Use AI Agent - Architecture & Implementation Plan

> Design document. The targets below are goals from the planning stage, not measured results. For what was built and verified, see `docs/FINDINGS.md`.

## Executive Summary

Building a computer-use AI agent that achieves **sub-1-second latency** by decoupling perception, inference, and execution into concurrent asynchronous loops. The goal is to eliminate the sequential bottleneck of traditional agents (capture → infer → act → repeat) and instead continuously stream data, process incrementally, and execute as soon as actions are available.

---

## Problem Analysis

### Traditional Approach Bottlenecks

```
Sequential Loop:
┌─────────────┐    ┌──────────┐    ┌─────────┐    ┌────────┐
│ Screenshot  │───▶│  Model   │───▶│  Wait   │───▶│ Action │
│  (200ms)    │    │ (800ms)  │    │ (50ms)  │    │ (100ms)│
└─────────────┘    └──────────┘    └─────────┘    └────────┘
Total: ~1150ms per action (minimum)
```

**Key Problems:**
1. **Back pressure**: Screen streams at 30 FPS (33ms/frame), model processes at ~2 FPS (500ms/frame)
2. **UI state drift**: UI changes while model generates coordinates
3. **Intent interruption**: User changes command mid-sentence
4. **Cost explosion**: Continuous awareness burns inference credits
5. **Stale actions**: Actions become invalid by execution time

### Target Architecture

```
Concurrent Loops:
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

Target: <1000ms from intent to execution
```

---

## Architecture Design

### 1. Perception Layer (Observe + Listen)

#### Screen Capture Module
**Technology:** WebRTC MediaStream API + Canvas

```python
class ScreenObserver:
    - Target: 30 FPS capture
    - Drop strategy: Keep only latest frame
    - Change detection: Perceptual hash diff (pHash)
    - Only send to model if significant change detected
    - Compress frames before transmission
```

**Key Features:**
- **Delta encoding**: Only capture regions that changed
- **Adaptive frame rate**: Reduce FPS during idle periods
- **Resolution scaling**: 1280x720 optimized for speed
- **Buffer size**: 1 (always latest, discard old)

#### Voice Capture Module
**Technology:** WebRTC AudioStream + Streaming STT

```python
class VoiceListener:
    - Phrase-based STT (local faster-whisper, or Deepgram when a key is set)
    - Chunk size: 100-200ms audio chunks
    - Intent buffer: Continuously updated transcript
    - Interruption detection: Clear buffer on pause/new intent
```

**Key Features:**
- **Streaming transcription**: Process audio chunks as they arrive
- **Intent versioning**: Track intent changes with timestamps
- **Confidence scoring**: Filter low-confidence partial transcripts
- **Wake word detection**: Optional activation trigger

### 2. Inference Layer

#### Model Selection
**Primary Choice:** GPT-4 Vision or Claude 3.5 Sonnet with:
- Vision capabilities for screen understanding
- Streaming response support
- Low reasoning overhead (avoid o1-style models)

**Optimization Strategies:**

1. **Prompt Caching**
   - Cache system instructions (saves 70-90% tokens)
   - Cache static UI elements
   - Only send deltas for changed regions

2. **Streaming Inference**
   - Start executing as soon as first complete command arrives
   - Don't wait for full response
   - Parse commands from partial JSON/structured output

3. **Parallel Inference**
   - Run multiple lightweight queries simultaneously
   - Separate "what changed" from "what to do"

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
**Output Format:** Structured JSON stream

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
**Technology:** PyAutoGUI / Playwright for browser / OS-level automation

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

**Validation Checks:**
1. **Coordinate bounds**: Ensure within screen dimensions
2. **Safety checks**: Blacklist dangerous commands
3. **Rate limiting**: Prevent action spam

**Staleness Detection:**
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

---

## Handling Key Challenges

### Challenge 1: Back Pressure (30 FPS capture, 2 FPS processing)

**Solution:**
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

**Solution:**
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

**Solution:**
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

**Solution:**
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

---

## Technology Stack

### Backend
- **Language**: Python 3.11+ (async/await support)
- **Framework**: FastAPI (WebSocket support)
- **Screen Capture**: `mss` or `pyautogui`
- **Audio**: `pyaudio` + WebRTC
- **Vision Model**: OpenAI GPT-4V or Anthropic Claude 3.5 Sonnet
- **STT**: local `faster-whisper` (default) or Deepgram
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

---

## Implementation Phases

### Phase 1: Core Loops (Week 1)
**Goal:** Get the four concurrent loops working independently

- [ ] Screen capture at 30 FPS with change detection
- [ ] Audio streaming with basic STT
- [ ] Simple inference loop (mock model responses)
- [ ] Action executor with validation

**Deliverable:** Basic prototype that captures, processes, and executes dummy commands

### Phase 2: Model Integration (Week 1-2)
**Goal:** Integrate real vision model with streaming

- [ ] GPT-4V or Claude integration
- [ ] Streaming response parsing
- [ ] Prompt caching implementation
- [ ] Command extraction from partial responses

**Deliverable:** Agent that can understand screen and execute real actions

### Phase 3: Optimization (Week 2)
**Goal:** Achieve <1s latency

- [ ] Implement staleness detection
- [ ] Add back pressure handling
- [ ] Optimize frame compression
- [ ] Add intent interruption handling
- [ ] Implement cost-saving strategies

**Deliverable:** Optimized agent with sub-1-second latency

### Phase 4: Benchmarking (Week 2-3)
**Goal:** Measure performance against traditional approach

- [ ] Build traditional sequential agent for comparison
- [ ] Create benchmark suite (10 common tasks)
- [ ] Measure latency, accuracy, cost
- [ ] Generate performance reports

**Deliverable:** Comprehensive benchmark results and analysis

---

## Benchmarking Strategy

### Metrics to Measure

1. **Latency**
   - Intent-to-action time (voice → execution)
   - Perception delay (screen change → model awareness)
   - Inference time (request → first command)
   - Execution time (command → screen change)

2. **Accuracy**
   - Command success rate
   - Coordinate accuracy (click targets)
   - Intent understanding accuracy
   - Stale action detection rate

3. **Efficiency**
   - Frames processed per second
   - Token usage per minute
   - API cost per task
   - CPU/memory usage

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

---

## Risk Mitigation

### Technical Risks

1. **Model Latency Too High**
   - Mitigation: Use faster models (GPT-4V Mini), aggressive caching
   - Fallback: Hybrid approach with local ML for simple actions

2. **WebRTC Overhead**
   - Mitigation: Use direct screen capture API, skip video codec
   - Fallback: HTTP polling with optimized frame diff

3. **Action Validation Failures**
   - Mitigation: Implement retry logic, confidence thresholds
   - Fallback: Ask user for confirmation on low-confidence actions

4. **Cost Explosion**
   - Mitigation: Aggressive caching, idle detection, local models for simple tasks
   - Fallback: Hybrid cloud/local architecture

### Safety Risks

1. **Dangerous Commands**
   - Mitigation: Whitelist/blacklist of commands
   - Safety: Never allow file deletion, system commands without confirmation

2. **Privacy Concerns**
   - Mitigation: Local processing option, encrypted transmission
   - Transparency: Clear indicators when agent is "watching"

3. **Unintended Actions**
   - Mitigation: Confidence thresholds, user override hotkey
   - Safety: Undo buffer for last N actions

---

## Success Criteria

### Must Have
- ✅ Sub-1-second latency for simple commands (95th percentile) — met in the simulated benchmark (p95 685 ms); the real local model is slower (2-4.5 s warm on CPU)
- ✅ Concurrent perception, inference, execution
- ✅ Handles back pressure gracefully
- ✅ Detects and drops stale actions
- ✅ Working demo with 5+ example tasks — the simulated benchmark has 10 tasks; a live microphone demo is still to be recorded
- ✅ Benchmark comparison vs traditional approach

### Nice to Have
- ✅ Intent interruption handling
- ✅ Cost optimization features
- ✅ Visual feedback UI
- ✅ Error recovery mechanisms
- ✅ Multi-modal feedback (visual + audio confirmation)

### Stretch Goals
- Advanced UI understanding (element hierarchy)
- Predictive action queuing
- Multi-step task planning
- Learning from user corrections

---

## Demo Scenario

**Showcase Task:**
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

---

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

---

## Next Steps

1. **Environment Setup**
   - Set up Python virtual environment
   - Install dependencies (OpenAI/Anthropic SDKs, automation libraries)
   - Configure API keys

2. **Prototype Core Loops**
   - Implement basic observe/listen/infer/execute loops
   - Test with mock data

3. **Model Integration**
   - Connect to GPT-4V or Claude
   - Implement streaming and prompt caching

4. **Optimization & Benchmarking**
   - Profile performance bottlenecks
   - Implement optimizations
   - Run comprehensive benchmarks

5. **Documentation & Demo**
   - Record demo video
   - Write findings document
   - Prepare GitHub repository

---

## Estimated Timeline

- **Week 1**: Core implementation + basic model integration
- **Week 2**: Optimization + benchmarking
- **Week 3**: Polish, demo, documentation

**Total:** 2-3 weeks for a production-quality prototype

---

## Conclusion

This architecture fundamentally rethinks computer-use agents by eliminating sequential bottlenecks. The key innovations:

1. **Concurrent loops** instead of sequential cycles
2. **Streaming inference** with partial command execution
3. **Staleness detection** to handle UI drift
4. **Intent versioning** for interruption handling
5. **Smart back pressure** management

The goal: a responsive agent that feels natural to interact with. The simulated benchmark measured a **55% lower p50 latency** (516 ms vs 1153 ms) and **64% lower estimated cost**; see `docs/BENCHMARKS.md` for the real local model run.
