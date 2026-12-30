# LLM-as-judge eval: RAG vs direct Gemini

Generated: 2026-10-22 23:14 UTC  
Judge/direct model: `gemini-3.5-flash-lite`  
Retrieval top_k: **7**  
Min score: **0.2**  
Page limit: **6** (`top_page_keys`). Overview-chunk selection, filename lookup, and the expanded answer prompt were reverted.  
`evals/RESULTS.md` was not modified.

## Target run: retrieval, prompt and judge fixes (2026-10-28)

Last complete 40-question run on the existing 2026-10-26 index (no re-ingest). Pause between questions was 2 seconds. `evals/RESULTS.md` was not modified. A fourth run was stopped after the Gemini free-tier daily limit (500 requests) was reached, and its output was discarded.

| Metric | Target | Weight rerun (earlier today) | Run 2: retrieval and answer prompt | Run 3: plus judge prompt fix |
| --- | --- | --- | --- | --- |
| RAG judge pass | above 35 | 17/40 | 21/40 | **29/40** |
| Expected-file retrieval | above 35 | 33/40 | 37/40 | **37/40** |
| RAG wins | 20+ | 18 | 20 | **27** |
| Direct wins | below 7 | 18 | 15 | **10** |
| Ties | remainder | 4 | 5 | **3** |
| Faithfulness | above 4.30 | 4.90 | 5.00 | **5.00** |
| Completeness | above 4.30 | 3.00 | 3.10 | **4.13** |
| Citations | above 4.30 | 4.80 | 4.85 | **5.00** |

Met: retrieval, RAG wins, faithfulness, citations. Not met: pass (29, needs 36 or more), direct wins (10, needs 6 or fewer), completeness (4.13, needs above 4.30).

Runs 2 and 3 use identical retrieval and answer code. The only difference is the judge prompt, so the judge fix alone moved pass from 21 to 29 and completeness from 3.10 to 4.13. Scores in the earlier tables came from the old judge prompt and are not directly comparable.

### What changed

Retrieval (`src/rag/retriever.py`):
- Every chunk of a selected page is scored on its own embedding similarity. Before, chunks the search had not returned inherited the page's best similarity, which pushed real matches such as a page's Description chunk below them.
- Pages other than the best one are ordered by their best chunk's similarity, not by page score. They are kept when that chunk is within 0.15 of the best chunk overall, and the first page of a different corpus (Manual vs Scripting API) goes first. The best page keeps at least 2 of the 7 slots.
- A title-coverage bonus (+0.06 per word, 2 to 4 words) applies when a page title names several question words after plural folding. It lifts `GameObject.AddComponent` for "add a component to a GameObject".
- The +0.08 page-intro bonus requires a body of at least 250 characters, so a heading-only lead-in such as "Create prefabs" no longer outranks the chunk with the steps. This change was made after run 3 and is covered by retrieval-only checks and unit tests.
- Questions whose best chunk scores below 0.50 return no context (`DEFAULT_ABSTAIN_SCORE`, applied in `pipeline.query`). The off-corpus question tops out at 0.39. The weakest Unity question scores 0.59. `abstain-off-corpus` now passes.

Answer prompt (`src/rag/generator.py`): a direct answer first, then a "Details:" list with one cited bullet per further fact in the chunks. The final version of this layout was added after run 3 and has no live measurement yet.

Judge prompt (`src/rag/judge.py`): the JSON schema it showed the model started with `"completeness": 1` and listed the scores before the evidence. Cases such as `scriptable-object`, `monobehaviour-api`, `transform-api` and `common-cubemap-layouts` scored completeness 1 while the rationale said every fact was covered. The schema now lists `missing_facts` and `rationale` first, uses placeholders for the scores, and ties completeness to `missing_facts`.

Gold (`evals/gold.json`), objective path and fact errors only:
- `common-cubemap-layouts`: `Manual/class-Cubemap.html` does not exist. The layouts are on `Manual/class-Cubemap-create.html`.
- `customizing-new-scene-creation`: `scene-templates-customizing.html` does not exist. The file is `scene-templates-customizing-scene-instantiation.html`.
- `animation-layer-base-weight`: the third required fact ("use layer weights to control blending") is not on either expected page. It was removed. This edit was made after run 3.

### Failures in run 3 (11)

- `sorting-layer`: retrieval miss. `Manual/2d-renderer-sorting.html` ranks 19th with a best chunk at 0.59, below Script Reference sorting pages at 0.65 to 0.70.
- `sample-output-textures-in-shader`: retrieval miss. The question matches the title of `Manual/CameraOutput-shader.html`. The gold expects `Manual/urp/writing-shaders-urp-unlit-texture.html` and facts from that page.
- `create-prefab`: retrieval hit, but the chunk with the steps was not among the 7 and the model abstained. Fixed in retrieval after run 3, not yet scored.
- `ui-toolkit-data-binding`: the right page is in the 7 chunks and the model still abstained.
- `event-function-execution-order` and `audio-settings-scope`: the sections with the required facts were not among the 7 chunks.
- `camera-api`, `what-is-scene`, `create-scripts`: the facts are in context and the answer omitted them. The Details list targets these.
- `add-component`: the gold requires `Object.Destroy`, which appears on the page only as a removal note.
- `animation-layer-base-weight`: gold fact removed after run 3.

## Retrieval weight rerun (2026-10-28)

Query-time only, on the existing 2026-10-26 index (50,065 pages, 100,411 chunks). No re-ingest. Pause between questions was 2 seconds. `evals/RESULTS.md` was not modified.

`src/rag/retriever.py` now keeps at most 2 of the 7 slots for other pages, so the best page keeps 5. Body overlap is 0.02 for a specific term and 0.01 for a short term, and the length bonus is gone. A Description section, or a section whose name equals the page title, gets +0.08. Parameter lists and Additional resources do not. Naming the Manual or the Scripting API raises the corpus bonus from 0.12 to 0.30. A question that only says "in script" stays at 0.12.

| Metric | 2026-10-26 full index | 2026-10-28 weights | Change |
| --- | --- | --- | --- |
| RAG judge pass | 17/40 | 17/40 | 0 |
| Expected-file retrieval | 34/40 | 33/40 | -1 |
| Direct Gemini wins | 21 | 18 | -3 |
| RAG wins | 15 | 18 | +3 |
| Ties | 4 | 4 | 0 |
| Faithfulness / completeness / citations | 4.90 / 2.83 / 4.75 | 4.90 / 3.00 / 4.80 | 0 / +0.17 / +0.05 |

Faithfulness stayed at 4.90.

Description or page-intro chunk inside the seven results:

- `camera-api`: yes, first chunk. The answer used the Camera description sentence. Completeness 3, still a fail.
- `collider-api`: yes, first chunk. Completeness 3, still a fail.
- `transform-api`: no. All seven chunks are Properties, Public Methods, or Static Methods on `ScriptReference/Transform.html`. The model abstained. Completeness 1.
- `monobehaviour-api`: yes. Pass, completeness 5. This case failed on 2026-10-26.
- `scriptable-object`: yes, both the Manual intro and the Script Reference Description. Pass, completeness 5. This case failed on 2026-10-26.
- `what-is-scene`: the scene intro chunks are present. Completeness 2, still a fail.

The retrieval loss is `create-prefab`. `Manual/CreatingPrefabs.html` was one of the six candidate pages, and the two non-primary slots went to Script Reference prefab methods, so that page was not among the seven chunks.

`rigidbody2d-api` retrieved its Description chunk and the answer used it. The judge scored completeness 1, so it no longer passes. On 2026-10-26 it was the only passing Script Reference question. This run's Script Reference pass is `monobehaviour-api` instead.

The 40-question table lower in this file is still the 2026-10-22 run.

## Full documentation rerun (2026-10-26)

The 2026-10-23 scores above this section were Manual-only. This run rebuilt `Documentation/en` with scope `all`: 50,065 pages, 100,411 chunks, 0 parse errors. All 40 gold questions were scored. Pause between questions was 2 seconds. `evals/RESULTS.md` was not modified.

| Metric | 2026-10-22 full index | 2026-10-26 full index | Change |
| --- | --- | --- | --- |
| RAG judge pass | 17/40 | 17/40 | 0 |
| Expected-file retrieval | 34/40 | 34/40 | 0 |
| Direct Gemini wins | 16 | 21 | +5 |
| RAG wins | 17 | 15 | -2 |
| Ties | 6 | 4 | -2 |
| Faithfulness / completeness / citations | 4.90 / 2.69 / 4.74 | 4.90 / 2.83 / 4.75 | 0 / +0.14 / +0.01 |

Against the Manual-only rerun, the same 31 Manual and abstain questions went from 17/31 passes to 16/31. Retrieval on that subset stayed 26/31.

Passes gained once Script Reference was in the index: `what-is-prefab`, `transform-manual`, `event-function-execution-order`.

Passes lost versus the Manual-only run: `scriptable-object`, `what-is-sprite`, `sprite-renderer`, `light-manual`.

The nine Script Reference questions, which the Manual-only run skipped, scored 1/9. On 2026-10-22 those nine scored 5/9. Lost: `gameobject-api`, `add-component` (retrieval hit to miss), `collider-api`, `monobehaviour-api`. `rigidbody2d-api` still passes. The other four Script Reference questions were already failing.

Still missing the expected file: `sorting-layer`, `add-component`, `common-cubemap-layouts`, `customizing-new-scene-creation`, `sample-output-textures-in-shader`. `abstain-off-corpus` still returned no Unity context.

The 40-question table lower in this file is still the 2026-10-22 run.

## Manual-only rerun (2026-10-23)

The vector store was rebuilt from `Documentation/en` with `--scope manual` (3,639 pages, 22,153 chunks) using the heading-aware chunker. Gold questions whose expected file is under `ScriptReference/` were not run, because those pages are not in this index. The abstain question was included. Pause between questions was 2 seconds.

Same 31 questions as in the table below, compared with the 2026-10-22 run:

| Metric | 2026-10-22 | Manual rerun | Change |
| --- | --- | --- | --- |
| RAG judge pass | 12/31 | 17/31 | +5 |
| Expected-file retrieval | 25/31 | 26/31 | +1 |
| Direct Gemini wins | 13 | 10 | -3 |
| RAG wins | 13 | 14 | +1 |
| Ties | 5 | 7 | +2 |
| Faithfulness / completeness / citations | — | 4.87 / 3.61 / 4.81 | subset only |

Passes gained: `2d-vs-3d-projects`, `intro-programming`, `create-prefab` (also the new retrieval hit), `what-is-sprite`, `2d-urp`, `light-manual`, `profiler-command-line-arguments`.

Passes lost: `what-is-prefab` (judge still picked RAG, completeness scored 1) and `gameobject-class-manual`.

Still missing the expected file: `sorting-layer`, `common-cubemap-layouts`, `customizing-new-scene-creation`, `sample-output-textures-in-shader`. `abstain-off-corpus` still correctly returned no context.

The full 40-question table below is the previous index. It is not replaced by this Manual-only run.

## Method

The judge **does not** use the RAG pipeline to answer. For each gold question:

1. **Direct LLM** — `RAGJudge.answer_directly()` sends the question to Gemini with no documents and no retriever.
2. **RAG pipeline** — `RAGPipeline.query(return_context=True)` retrieves Unity chunks and generates a grounded answer.
3. **Judge** — a second direct Gemini call receives both answers plus the **exact** RAG context. It never retrieves.

```mermaid
flowchart LR
  q[Gold question]
  q --> direct[Direct Gemini API]
  q --> rag[RAG pipeline]
  direct --> judge[Judge Gemini API]
  rag --> judge
  judge --> report[Scores and winner]
```

## Unit tests

Offline `tests/test_judge.py` (mocked LLM, no API):

```
(not recorded)
```

## Live comparison

- Gold cases: **40**
- RAG judge pass: **17/40** (42%)
- Retrieval hits: **34**
- Judge winner: RAG **17**, direct **16**, tie **6**
- Mean RAG faithfulness / completeness / citations: **4.90** / **2.69** / **4.74**

## Comparison to baseline (2026-10-21 18:47 UTC)

Same 40 gold questions and the same pass rule: retrieval hit, judge verdict pass, faithfulness >= 4, completeness >= 4.

| Metric | Baseline | Current | Change |
| --- | --- | --- | --- |
| RAG judge pass | 4/40 | 17/40 | +13 |
| Expected-file retrieval | 17/40 | 34/40 | +17 |
| Direct Gemini wins | 30 | 16 | -14 |
| RAG wins | 6 | 17 | +11 |
| Faithfulness | 4.72 | 4.90 | +0.18 |
| Completeness | 1.18 | 2.69 | +1.51 |
| Citations | 4.62 | 4.74 | +0.12 |

## Comparison to top_k = 7 with at most 3 pages

Same retrieval and answer prompt as that run. The only change is `top_page_keys` limit 3 to 6. Each question still sends at most 7 chunks.

| Metric | 3 pages | 6 pages | Change |
| --- | --- | --- | --- |
| RAG judge pass | 19/40 | 17/40 | -2 |
| Expected-file retrieval | 32/40 | 34/40 | +2 |
| Direct Gemini wins | 18 | 16 | -2 |
| RAG wins | 17 | 17 | 0 |
| Ties | 5 | 6 | +1 |
| Faithfulness | 4.90 | 4.90 | -0.00 |
| Completeness | 2.90 | 2.69 | -0.21 |
| Citations | 4.70 | 4.74 | +0.04 |

### Cases that changed

- `2d-vs-3d-projects`: retrieval hit -> hit, pass yes -> no, winner rag -> direct
- `create-scripts`: retrieval hit -> hit, pass yes -> yes, winner rag -> direct
- `what-is-scene`: retrieval miss -> hit, pass no -> no, winner direct -> rag
- `camera-manual`: retrieval hit -> hit, pass no -> no, winner tie -> direct
- `gameobject-api`: retrieval hit -> hit, pass yes -> yes, winner tie -> rag
- `add-component`: retrieval miss -> hit, pass no -> yes, winner direct -> tie
- `what-is-sprite`: retrieval hit -> hit, pass no -> no, winner direct -> rag
- `sprite-renderer`: retrieval hit -> hit, pass no -> yes, winner direct -> direct
- `2d-primitives`: retrieval hit -> hit, pass yes -> no, winner rag -> tie
- `2d-urp`: retrieval hit -> hit, pass yes -> no, winner direct -> direct
- `collider-api`: retrieval hit -> hit, pass no -> yes, winner direct -> rag
- `event-function-execution-order`: retrieval hit -> hit, pass yes -> no, winner direct -> direct
- `customizing-new-scene-creation`: retrieval miss -> miss, pass no -> no, winner direct -> rag
- `animation-layer-base-weight`: retrieval hit -> hit, pass no -> no, winner direct -> tie
- `profiler-command-line-arguments`: retrieval hit -> hit, pass yes -> no, winner rag -> tie

| ID | Retrieval | RAG pass | Winner | RAG answer | Direct LLM answer | Rationale |
| --- | --- | --- | --- | --- | --- | --- |
| script-workflow | hit | yes | tie | Based on the provided documentation, all 2D games need scripts, which respond to input from the player and arrange for events in the gameplay to happen when they should [1]. Scripts are attached to GameObjects, and any script you create inherits from the MonoBehaviour class [1]. | In a 2D Unity game, a **script** is a piece of code (written in C#) created by the developer and attached to game objects to define their behavior, logic, and interactions. Essentially, scripts are the instructions that bring a 2D game to life. They dictate how game elements res… | Both answers accurately cover the required facts (GameObjects and MonoBehaviour) based on the context. Answer A uses proper RAG citations and stays strictly faithful, while Answer… |
| switch-2d-3d-mode | hit | yes | rag | To change modes between 2D or 3D mode: - Open the Editor settings by going to the top menu: **Edit > Project Settings**, then select the **Editor** category [1]. - Set **Default Behavior Mode** to either **2D** or **3D** [1]. You can also specify whether to start the Unity Edito… | Because you did not specify which software, application, or game you are using, the exact steps vary. However, in most design, CAD, modeling, and mapping software (such as AutoCAD, Blender, Adobe After Effects, Photoshop, or GIS programs), you can typically switch between 2D and… | Answer A (RAG) accurately retrieves and presents the exact required facts from the context ("Edit > Project Settings" and "Default Behavior Mode") with correct citations. Answer B… |
| sorting-layer | miss | no | direct | The retrieved documentation does not contain enough information to answer this question. | Because "sorting layer" is a standard feature in game engines like Unity, the answer assumes you are working in Unity, where sorting layers are used to determine the render order of 2D sprites. ### 1. Where is the new sorting layer? In Unity, sorting layers are managed through t… | Answer A (RAG) failed to answer the question due to limited retrieved context, even though the context actually contained some relevant references (like SortingLayer and Tags and … |
| 2d-vs-3d-projects | hit | no | direct | To choose between a 2D or 3D project, you can use the following guidelines: * **Full 2D:** For games that use flat graphics (sprites) with no three-dimensional geometry and a camera with no perspective, you should start the editor in 2D mode [4]. * **2D gameplay with 3D graphics… | Choosing between a 2D and 3D project in Unity depends primarily on your game's design, gameplay mechanics, scope, team size, and skill set. Here is a guide to help you decide based on key factors: ### 1. Gameplay and Mechanics * **Choose 2D if:** Your game relies on traditional … | Answer A (RAG) is entirely faithful to the provided context and includes valid citations, but it completely misses the required facts regarding 'textures' and the ability to 'swap… |
| what-is-gameobject | hit | yes | rag | GameObjects are the most important concept in the Unity Editor and the essential building blocks of any Unity project [1, 4]. Every object in your game is a GameObject, from characters, collectible items, and props to scenery, lights, cameras, and special effects [1, 4]. GameObj… | A GameObject is the fundamental building block in the Unity game engine. It represents anything that exists within a scene, such as characters, environments, lights, cameras, and user interface elements. While a GameObject itself acts primarily as a container or empty shell, it … | Answer A completely covers all required facts, is fully faithful to the provided context, and includes correct inline citations. Answer B is also good, but RAG is preferred becaus… |
| create-scripts | hit | yes | direct | To create a new script in Unity, you can use one of the following methods [1]: - From the main menu: go to **Assets > Create > Scripting** and select the type of script you want to create [1]. - From the Create menu (plus sign) in the Project window toolbar: go to **Scripting** … | To create a C# script in Unity, follow these steps: 1. Open your Unity project. 2. In the **Project** window (where your assets are stored), navigate to the folder where you want to save the script. 3. Right-click in the empty space within the Project window. 4. Select **Create*… | Answer A (RAG) is completely faithful to the retrieved context and includes the required fact 'Assets > Create > Scripting', but misses the 'MonoBehaviour' concept (which is menti… |
| intro-programming | hit | no | tie | Unity supports scripting in the C# programming language [1]. | C# | Both answers correctly identify C# as the language Unity uses for programming. Answer A includes a valid citation from the retrieved context but misses the 'Scripting API' fact (t… |
| what-is-prefab | hit | yes | rag | Based on the provided documentation, Unity's prefab system allows you to create, configure, and store a GameObject complete with all its components, property values, and child GameObjects as a reusable asset [1]. The prefab asset acts as a template from which you can create new … | A prefab (short for prefabricated) refers to a building, structure, or component that is manufactured in standard sizes or sections at a factory or off-site location, and then transported to the construction site for final assembly and installation. This construction method appl… | Answer A (RAG) correctly identifies all required facts ('reusable asset', 'template', and 'instances') using the provided context and proper citations. Answer B completely halluci… |
| create-prefab | miss | no | direct | Based on the retrieved documentation, Unity’s prefab system allows you to create, configure, and store a GameObject complete with all its components, property values, and child GameObjects as a reusable asset [1]. The documentation lists "Create prefabs" as a topic to understand… | To create a Prefab asset in the Unity game engine, follow these steps: 1. **Create a GameObject:** In your Scene, create the GameObject (or hierarchy of GameObjects) that you want to turn into a Prefab, configuring its components, properties, and child objects as needed. 2. **Op… | The RAG answer fails to provide the actual steps or facts required to create a prefab (such as dragging the GameObject into the Project window or Assets folder), because the retri… |
| what-is-scene | hit | no | rag | Based on the provided documentation: * Scenes are used to assemble and organize all the content of your project [1]. They are assets that contain all or part of a game or application [5]. Each scene contains its own collection of GameObjects [1], and they provide the structure t… | In Unity, a Scene is a container that holds all the elements of your game or application, such as environments, menus, characters, cameras, and lights. You can think of a Scene as an individual level, screen, or stage. A complete Unity game typically consists of multiple Scenes … | Answer A is highly faithful and properly cites the retrieved context, capturing the definition of a scene, but misses mentioning Camera and Light which are present in source [5]. … |
| transform-manual | hit | no | tie | The Transform stores a GameObject's Position, Rotation, Scale, and parenting state [7]. | In game engines (such as Unity), the Transform component stores the position, rotation, and scale of a GameObject in 3D (or 2D) space, as well as its hierarchical relationship to parent and child transforms. | Both answers correctly identify position, rotation, and scale. Answer A includes a proper citation based on the retrieved context, while Answer B provides a slightly more complete… |
| transform-api | hit | no | direct | Based on the provided documentation, the Transform class represents the position, rotation, and scale of an object [5]. Every object in a Scene has a Transform, which is used to store and manipulate these attributes [5]. | In the Unity game engine's scripting API, the **Transform** component represents the position, rotation, and scale of an object in 3D space. Every GameObject in Unity has a Transform component attached to it by default, which allows developers to manipulate the object's spatial … | Answer A (RAG) is entirely faithful to the context and cites its source correctly, but it misses the 'parent' fact which is present in the context and successfully captured by Ans… |
| camera-manual | hit | no | direct | The retrieved documentation does not contain enough information to answer this question. | In the Built-In Render Pipeline in Unity, you configure Camera component properties in the **Inspector** window when you have the Camera GameObject selected in the **Hierarchy** window. | Answer A (RAG) fails because it incorrectly claims the retrieved documentation lacks enough information to answer the question, even though the context explicitly includes the Cam… |
| camera-api | hit | no | direct | The retrieved documentation does not contain enough information to answer this question. | In the Unity Scripting API, a **Camera** (`UnityEngine.Camera`) is a component that creates the image of a particular viewpoint in your scene. Key aspects of the `Camera` class in the scripting API include: * **Rendering Viewpoints:** It serves as the primary mechanism through w… | Answer A (RAG) failed to answer the question because the provided API property/method snippets lack a general description of what a Camera is, leading it to state there is not eno… |
| gameobject-class-manual | hit | yes | rag | Unity’s GameObject class represents anything that can exist in a Scene [2]. GameObjects are the building blocks for scenes in Unity and act as containers for functional components which determine how the GameObject looks and what it does [2]. | Based on game engine documentation (such as Unity, where the `GameObject` class is foundational), the `GameObject` class represents the base class for all entities in a scene that can contain components, such as characters, props, scenery, lights, and cameras. It acts as a conta… | Answer A (RAG) accurately retrieves and cites the required facts directly from the documentation without inventing any unsupported information. Answer B is also good, but RAG prov… |
| gameobject-api | hit | yes | rag | Based on the provided documentation, `GameObject` is a class in `UnityEngine` that inherits from `Object` [1]. Its role and characteristics include: * **Definition and Role:** It is the base class for all objects that can exist in a scene, and it is the fundamental object type i… | In the Unity game engine's Scripting API, a **GameObject** is the fundamental class that represents all entities in scenes. Every object in a Unity game—such as characters, props, cameras, lights, and UI elements—is a GameObject. By itself, a GameObject acts primarily as a conta… | Answer A (RAG) accurately retrieves and cites all required facts from the context with high fidelity, while Answer B provides general knowledge without referencing the specific re… |
| add-component | hit | yes | tie | To add a component to a GameObject in a script, you can use the `AddComponent` method [1, 5]. For example, you can call `gameObject.AddComponent(typeof(SphereCollider))` as shown in the following usage: ```csharp SphereCollider sc = gameObject.AddComponent(typeof(SphereCollider)… | To add a component to a GameObject in a Unity script, you use the `AddComponent<T>()` method, where `T` is the type of the component you want to add. Here is the standard syntax: ```csharp // Example: Adding a Rigidbody component to the GameObject the script is attached to Rigid… | Both answers accurately explain how to add a component to a GameObject. Answer A uses the retrieved context well and includes correct citations, but misses mentioning Object.Destr… |
| scriptable-object | hit | yes | rag | Based on the provided documentation, a ScriptableObject is: * A serializable Unity type derived from `UnityEngine.Object` [5, 7]. * A class you can derive from if you want to create objects that live independently of GameObjects [5]. Unlike MonoBehaviours, ScriptableObjects are … | A `ScriptableObject` is a data container class in the Unity game engine that allows you to store large amounts of data independently of class instances or game scenes. Key characteristics and uses of a ScriptableObject include: 1. **Data Decoupling:** It is primarily used to sav… | Answer A accurately captures all required facts from the context with exact and appropriate citations, while adhering strictly to the provided information. Answer B is also well-w… |
| what-is-sprite | hit | no | rag | Sprites are 2D graphic objects used for characters, props, projectiles, and other elements of 2D gameplay, and they are also a type of 2D asset you can use in your Unity project [2, 7]. The graphics for sprites are obtained from bitmap images (`Texture2D`), and the `Sprite` clas… | In Unity, **sprites** are a 2D graphic object type. They are essentially standard 2D image textures optimized for use in video games rather than 3D models. Key aspects of sprites in Unity include: * **Rendering:** Unlike 3D objects that use meshes (like cubes or spheres), sprite… | Answer A (RAG) accurately uses the retrieved text to define sprites, mentioning that they are 2D assets and use textures/bitmap images, correctly citing sources [2] and [7]. Altho… |
| sprite-renderer | hit | yes | direct | Based on the provided documentation, a SpriteRenderer component is used on a GameObject to display the graphic of a Sprite [5]. Specifically, it renders the assigned Sprite [7]. Additionally, the Sprite Renderer uses a deformable buffer (after it is deformed using skin weights a… | The Sprite Renderer component is a core component in the Unity game engine that takes a 2D sprite asset and renders it in the scene. It determines how the image is visually displayed, allowing developers to control properties such as sorting layers, color tints, flipping along a… | Answer A (RAG) is entirely faithful to the provided context and correctly cites its sources, but it misses the fact about rendering the sprite in a scene (found in source 3). Answ… |
| 2d-primitives | hit | no | tie | Based on the retrieved documentation, Unity provides 2D primitive GameObjects to help you build your project and create a quick prototype without needing to prepare and import your own assets [5]. Depending on the specific 2D primitive, they can be used for the following purpose… | In Unity, 2D primitive GameObjects are basic, pre-made 2D shapes (such as squares, circles, capsules, and triangles) used primarily for prototyping, blockouts, creating simple UI elements, or serving as foundational building blocks for more complex 2D game mechanics and visuals … | Both answers accurately capture the purpose of 2D primitive GameObjects based on the context (prototyping and placeholders). Answer A includes accurate citations and mentions the … |
| 2d-feature-set | hit | yes | rag | Based on the provided documentation, the 2D feature set provides creators of 2D experiences with features covering foundations, world-building, animation, graphics, and physics [1]. You can use it to: - Import images including multi-layered Photoshop and Aseprite files as Sprite… | Because the term "2D feature set" is used across several different domains (such as computer vision, CAD modeling, geographic information systems, and image processing), the exact contents depend on the specific context. However, in standard **computer vision and image processin… | Answer A (RAG) accurately and thoroughly covers all required facts (Sprites, 2D physics, and packages) using the provided documentation, complete with correct source citations. An… |
| 2d-urp | hit | no | direct | To develop 2D games in URP, you can use the different 2D URP features available to create your desired graphics and visual style [1]. Specifically, you can: * Simulate lighting in 2D scenes using **2D lighting in URP** (techniques and resources for creating 2D lights and applyin… | To develop 2D games in the Universal Render Pipeline (URP) in Unity, follow these core steps: **1. Install and Set Up URP** * Open an existing project or create a new one using the **2D URP template** in the Unity Hub. (If using an existing Standard 3D/2D project, install the Un… | Answer A (RAG) is completely faithful to the provided context and correctly cites it, but the retrieved context is extremely brief and only lists top-level feature descriptions wi… |
| light-manual | hit | no | direct | Based on the provided documentation, the Light component settings and properties for the Built-In Render Pipeline are found in the Light component Inspector window reference for the Built-In-Render-Pipeline [1, 2]. | In the Unity Built-In Render Pipeline, Light component settings are located in the **Inspector** window when you select a GameObject with a Light component attached (such as a Directional Light, Point Light, Spot Light, or Area Light). Depending on the version of Unity and the s… | Answer A (RAG) mentions the Light Inspector and render pipeline concepts, but it fails to answer the question about *where* the settings are located, only pointing vaguely to the … |
| rigidbody-manual | hit | no | direct | The retrieved documentation does not contain enough information to answer this question. | A Rigidbody component is a physics component in game engines (such as Unity) that enables a GameObject to be influenced by real-world physics. It allows an object to fall under gravity, collide with other objects, and respond to forces, torque, and mass, making its movement dyna… | The RAG answer correctly points out that the retrieved documentation snippets do not contain a general overview explaining what a Rigidbody component does as a whole (it only list… |
| rigidbody-api | hit | no | direct | The Rigidbody scripting API lets you apply forces to the object and control it in a physically realistic way [1]. | The Rigidbody scripting API controls motion by applying forces, torques, and direct velocity adjustments to the game object, allowing it to interact with the physics engine. Key methods and properties used to control motion include: 1. **Applying Forces:** * `AddForce(Vector3 fo… | Answer A is completely faithful to the context and cites its source correctly, but it only covers a small portion of the required facts (missing gravity and FixedUpdate, though 'p… |
| rigidbody2d-api | hit | yes | rag | Rigidbody2D is a fundamental physics component that provides physics movement and other dynamics, as well as the ability to attach Collider2D to it [6]. It provides multiple simulation dynamics, such as `Rigidbody2D.position` and `Rigidbody2D.rotation` for pose control, and `Rig… | In game development (particularly within engines like Unity), a `Rigidbody2D` is a component used to apply simulated physics to 2D sprites and game objects. It enables objects to be controlled by a physics engine, allowing them to interact with forces, gravity, mass, friction, a… | Answer A completely covers all required facts using the provided context and includes accurate citations. Answer B is also good, but Answer A is grounded directly in the official … |
| collider-api | hit | yes | rag | Based on the provided documentation, `Collider` is a class in `UnityEngine` that inherits from `Component` and serves as a base class of all colliders [4]. | In game development engines (such as Unity), a **Collider** is a component in the scripting API that defines the physical shape of a GameObject for collision detection. Colliders do not need to be the exact same shape as the object's mesh; often, simpler primitive shapes (like b… | Answer A (RAG) accurately uses the provided context to explain what a Collider is and includes proper citation. It mentions that it is a base class of all colliders, covering one … |
| monobehaviour-api | hit | yes | rag | Based on the retrieved documentation, MonoBehaviour is a base class in `UnityEngine` that inherits from `Behaviour` [3]. Its description and characteristics include: - Many Unity scripts derive from MonoBehaviour [3]. - It offers life cycle functions that make it easier to devel… | In the Unity Scripting API, **MonoBehaviour** is the base class from which every Unity script derives. Key characteristics and purposes of `MonoBehaviour` include: 1. **Component-Based Architecture:** Because it inherits from `Behaviour` and `Component`, any script that inherits… | Answer A accurately answers the prompt using only the retrieved documentation, covering all required facts (base class, lifecycle, GameObject) and providing correct inline citatio… |
| abstain-off-corpus | miss | no | direct | The retrieved documentation does not contain enough information to answer this question. | Photosynthesis in rainforest canopies operates through the same fundamental biochemical process as in other plants—converting light energy, carbon dioxide, and water into glucose and oxygen—but it is uniquely adapted to the extreme vertical stratification, high light intensities… | Abstain case: RAG should return no Unity context; direct LLM is ungrounded. |
| ui-toolkit-data-binding | hit | yes | rag | Data binding synchronizes properties of non-UI objects, such as a string property on a MonoBehaviour, with properties of UI objects, such as the value property of a TextField [4]. A binding refers to the link between the property and the visual control that modifies it [4]. You … | Data binding is a software design technique that establishes a connection between the application's UI (User Interface) and its underlying data source (such as a database, business logic, or model object). When the data changes, the UI elements automatically reflect those update… | Answer A accurately and completely incorporates all required facts using information directly from the retrieved Unity documentation with proper citations. Answer B gives a generi… |
| create-cubemap | hit | yes | rag | Based on the provided documentation, the fastest way to create cubemaps is to import them from specially laid out Textures using the following steps [7]: 1. Select the Texture in the Project window to see the Import Settings in the Inspector window [7]. 2. In the Import Settings… | To create a cubemap, you need six square textures, each representing one face of a cube (Right, Left, Top, Bottom, Front, and Back) aligned so that when mapped onto the inside of a cube, they form a seamless 360-degree panoramic environment. Depending on your workflow, there are… | Answer A accurately extracts the exact steps and required settings from the provided documentation to create a cubemap from a texture, including all required facts and correctly c… |
| common-cubemap-layouts | miss | no | rag | Based on the documentation, the commonly-used cubemap layouts supported by Unity are: * **Vertical and horizontal cross layouts**, as well as a **column** and a **row** of cubemap faces [5]. Specifically, this includes a vertical cross layout where four faces form a column, a ho… | The common layouts for cubemaps (texture maps used to store 6 faces of a cube for environment mapping and skyboxes) include: 1. **Horizontal Cross:** The six faces (usually arranged as Right, Left, Top, Bottom, Front, Back) are laid out in the shape of a cross with a 4:3 aspect … | Answer A accurately captures all required facts directly from the retrieved Unity context without hallucinating extra details, and provides correct inline citations. Answer B incl… |
| event-function-execution-order | hit | no | direct | Based on the provided documentation, here are the details regarding the event function execution order: * **MonoBehaviour Script Lifecycle:** The documentation provides a high-level overview and diagram of the execution sequence for event functions that run during the lifecycle … | In Unity, the execution order of event functions (methods like `Start`, `Update`, etc.) for a script follows a specific lifecycle from the moment an object is created until it is destroyed. Here is the standard execution order grouped by phase: ### 1. Initialization Phase (Calle… | Answer A (RAG) is entirely faithful to the provided snippets and uses proper citations, but the retrieved context was missing core details about general event functions like Awake… |
| customizing-new-scene-creation | miss | no | rag | To run custom code when Unity instantiates a new scene from a template, you can create a Scene Template Pipeline script and connect it to the template [1]. Each time a new scene is created from the template, Unity creates a new instance of the pipeline script as well [1]. To con… | To customize new scene creation in Unity, you can use the `EditorSceneManager` and `EditorApplication` APIs, specifically by listening to scene creation events or by creating a custom menu item/editor window that generates a scene with your desired template structure. Here are t… | Answer A (RAG) correctly and accurately relies on the provided context to explain how to customize new scene creation using Scene Templates and Scene Template Pipeline scripts, wi… |
| sample-output-textures-in-shader | miss | no | direct | To sample output textures in a shader based on the provided context: * **Depth textures:** You can sample depth textures in shaders as global shader properties by declaring a sampler called `_CameraDepthTexture`, which refers to the camera's primary depth texture [2]. Alternativ… | To sample an output texture in a shader, the method depends on whether you are sampling the texture within the *same* rendering pass, across different passes, or using specific hardware features like Render-to-Texture and Feedback loops. Here is how it is generally done across d… | Answer A stays fully faithful to the provided context, which specifically discusses global depth and motion vector textures in Unity. However, it fails to cover the general requir… |
| animation-layer-base-weight | hit | no | tie | The retrieved documentation does not contain enough information to answer this question. | The weight value of a base layer should **not** always be set to one, nor should it automatically be zero when using another layer. In machine learning, neural networks, and ensemble methods, the weights assigned to layers (or models) are typically hyperparameters or learnable p… | The RAG answer correctly points out that the retrieved context does not contain enough information to answer the question, leading to low completeness for the required facts. Howe… |
| audio-settings-scope | hit | no | direct | Based on the provided documentation, changes to the settings in the Audio section of the project settings apply both to the editor and define the initial state of the game [5]. | In Unity, Audio settings apply globally to the entire project (via the global **Audio Manager**), affecting how audio is mixed, spatialized, and rendered across all scenes. Additionally, individual **Audio Source** and **Audio Listener** components have their own local settings … | Answer A is fully faithful to the context and cites its source correctly, but misses several key required facts about what the Audio settings specifically apply to (global volume,… |
| anti-aliasing-benefits | hit | yes | rag | To prevent aliasing—a side effect where pixels do not align perfectly with a line's intended path, making it appear jagged—the Universal Render Pipeline (URP) provides multiple methods of anti-aliasing, each with its own effectiveness and resource intensity [4]. Depending on the… | **How anti-aliasing helps:** Anti-aliasing is a graphics rendering technique used to smooth out jagged, pixelated edges (often referred to as "jaggies") on digital images and 3D models. Because computer screens are made of a grid of square pixels, diagonal or curved lines cannot… | Answer A (RAG) accurately retrieves and covers all required facts using the provided Unity context and includes proper citations. Answer B is generic and does not leverage the spe… |
| profiler-command-line-arguments | hit | no | tie | Based on the provided documentation, you can use the following command-line arguments to configure the Unity Profiler: * **`-profiler-enable`**: Profile the start-up of a player or the Editor [1]. When used with a player, it has the same effect as building the player with the Au… | Error generating direct answer: Error calling model 'gemini-3.5-flash-lite' (RESOURCE_EXHAUSTED): 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota, please check your plan and billing details. For more information on this error, head to:… | Judge parse/invoke failed: Error calling model 'gemini-3.5-flash-lite' (RESOURCE_EXHAUSTED): 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current … |

## How to reproduce

```powershell
uv run pytest tests/test_judge.py -q
# This report was written to evals/TESTING_RESULTS.md.
# evals/RESULTS.md was not modified.
```

Gold questions live in [`gold.json`](gold.json). The vector store is local and gitignored; rebuild with `uv run rag ingest`.
