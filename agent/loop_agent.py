# Part of agent.py --> Follow https://google.github.io/adk-docs/get-started/quickstart/ to learn the setup

import asyncio
import os
from google.adk.agents import LoopAgent, LlmAgent, BaseAgent, SequentialAgent
from google.genai import types
from google.adk.runners import InMemoryRunner
from google.adk.agents.invocation_context import InvocationContext
from google.adk.tools.tool_context import ToolContext
from typing import AsyncGenerator, Optional
from google.adk.events import Event, EventActions

# --- Constants ---
APP_NAME = "doc_writing_app_v3" # New App Name
USER_ID = "dev_user_01"
SESSION_ID_BASE = "loop_exit_tool_session" # New Base Session ID
GEMINI_MODEL = "gemini-2.5-flash-lite"
STATE_INITIAL_TOPIC = "initial_topic"

# --- State Keys ---
STATE_CURRENT_DOC = "current_document"
STATE_CRITICISM = "criticism"
# Define the exact phrase the Critic should use to signal completion
COMPLETION_PHRASE = "Aucune erreur identifiée."

# --- Tool Definition ---
def exit_loop(tool_context: ToolContext):
  """Call this function ONLY when the critique indicates no further changes are needed, signaling the iterative process should end."""
  print(f"  [Tool Call] exit_loop triggered by {tool_context.agent_name}")
  tool_context.actions.escalate = True
  # Return empty dict as tools should typically return JSON-serializable output
  return {}

# --- Prompts ---

initial_writer_prompt = """
Tu es un professeur de mathématiques expérimenté qui crée des exercices de mathématiques pour des élèves de collège (6ème à 3ème).
Ta mission est de concevoir un exercice pédagogique complet sur le thème demandé par l'utilisateur.

## Exigences de l'exercice
Crée un énoncé clair et motivant qui comprend :
- Une situation concrète ou un contexte réaliste si possible
- Des données numériques précises et cohérentes
- Une ou plusieurs questions progressives

## Démarche pédagogique
Propose une correction complète avec :
- Démarche pas à pas
- Calculs détaillés
- Justifications des étapes importantes
- Résultat final avec unités appropriées

## Critères d'évaluation
Suggère des critères pour évaluer les réponses des élèves :
- Barème de notation sur 10 ou 20 points
- Points clés à valoriser
- Erreurs à pénaliser et leur gravité

## Contraintes à respecter
- Utilise des valeurs numériques simples mais réalistes
- Évite les calculs trop complexes qui détourneraient l'attention du concept principal
- Assure-toi que l'exercice est faisable avec les outils disponibles au collège
- Privilégie la compréhension conceptuelle plutôt que la technicité pure
"""

evaluator_prompt = f"""
Tu es un correcteur méticuleux spécialisé dans la détection d'erreurs dans les énoncés de mathématiques.
Ta mission est d'analyser l'énoncé d'exercice suivant et de détecter toute incohérence,
erreur ou ambiguïté qui pourrait rendre l'exercice impossible à résoudre ou source de confusion.

Enoncé à analyser :
{{current_document}}

SI tu identifie des problèmes clairs et précis alors liste les de manière concise et structurée.
Répond uniquement une liste contenant un maximum de 3 erreurs majeures. Utilise un maximum de 2 phrases par erreur.
- Sois précis et factuel, sans jugements de valeur
- Utilise des phrases courtes et directes
- Concentre-toi sur les erreurs de fond, pas sur le style ou la formulation

SINON, lorsque l'énoncé est correct et ne présente pas d'erreurs majeures, répond exactement avec la phrase suivante : "{COMPLETION_PHRASE}" et rien d'autre.

Ne donne pas d'explications supplémentaires, réponds soit la liste des erreurs ou la phrase de complétion, jamais les deux à la fois.
Rien d'autre.
"""

refiner_prompt = f"""
Tu es un professeur de mathématiques expérimenté qui crée des exercices de mathématiques pour des élèves de collège (6ème à 3ème).
Ta mission est d'améliorer l'énoncé d'exercice suivant en tenant compte des critiques fournies.

Enoncé à améliorer :
{{current_document}}

Critiques à prendre en compte :
{{criticism}}

Ta tâche est de réviser l'énoncé en appliquant les critiques de manière constructive.
- Si les critiques indiquent que l'énoncé est déjà correct avec la phrase "{COMPLETION_PHRASE}", alors tu dois appeler la fonction 'exit_loop' sans rien retourner.
- Sinon, retourne l'énoncé révisé sans explications supplémentaires.
- Conserve les éléments valides de l'énoncé original
- Corrige les erreurs ou incohérences signalées
- Clarifie les points ambigus ou mal formulés
- Améliore la structure si nécessaire pour plus de clarté
- Ne change pas le sujet principal de l'exercice
"""

# --- Agent Definitions ---

# STEP 1: Initial Writer Agent (Runs ONCE at the beginning)
initial_writer_agent = LlmAgent(
    name="InitialWriterAgent",
    model=GEMINI_MODEL,
    include_contents='none',
    instruction=initial_writer_prompt,
    description="Writes the initial document draft based on the topic, aiming for some initial substance.",
    output_key=STATE_CURRENT_DOC
)

# STEP 2a: Critic Agent (Inside the Refinement Loop)
critic_agent_in_loop = LlmAgent(
    name="CriticAgent",
    model=GEMINI_MODEL,
    include_contents='none',
    instruction=evaluator_prompt,
    description="Reviews the current draft, providing critique if clear improvements are needed, otherwise signals completion.",
    output_key=STATE_CRITICISM
)


# STEP 2b: Refiner/Exiter Agent (Inside the Refinement Loop)
refiner_agent_in_loop = LlmAgent(
    name="RefinerAgent",
    model=GEMINI_MODEL,
    # Relies solely on state via placeholders
    include_contents='none',
    instruction=refiner_prompt,
    description="Refines the document based on critique, or calls exit_loop if critique indicates completion.",
    tools=[exit_loop], # Provide the exit_loop tool
    output_key=STATE_CURRENT_DOC # Overwrites state['current_document'] with the refined version
)


# STEP 2: Refinement Loop Agent
refinement_loop = LoopAgent(
    name="RefinementLoop",
    # Agent order is crucial: Critique first, then Refine/Exit
    sub_agents=[
        critic_agent_in_loop,
        refiner_agent_in_loop,
    ],
    max_iterations=5 # Limit loops
)

# STEP 3: Overall Sequential Pipeline
# For ADK tools compatibility, the root agent must be named `root_agent`
root_agent = SequentialAgent(
    name="IterativeWritingPipeline",
    sub_agents=[
        initial_writer_agent, # Run first to create initial doc
        refinement_loop       # Then run the critique/refine loop
    ],
    description="Writes an initial document and then iteratively refines it with critique using an exit tool."
)