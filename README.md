# Travel Booking Workflow with LangGraph

This project is a Travel Booking Workflow application built using **LangGraph** and **LangChain**. It demonstrates how to build an agentic AI workflow that orchestrates multiple steps to book travel.

## Commands

    pip install -r requirements.txt
    python langgraph_workflow_simulate.py
    git init
    git add .
    git commit -m "Initial Commit"
    git remote add origin [REMOTE_URL]
    git push -u origin master

  

## Core Purpose

The application automates a travel booking process by moving through a series of defined states (nodes) in a graph. It handles:

1. **Parsing Requests**: Interprets natural language travel requests (e.g., "NYC to London").
2. **Searching**: Looks for flights and hotels.
3. **Filtering & Ranking**: Applies compliance rules (budget, class, ratings) and ranks the best options.
4. **Human-in-the-loop**: Presents options to a user for selection/approval.
5. **Booking**: Simulates the final booking and confirmation process.

## Key Files

* `langgraph_workflow_simulate.py`:
    * This is a fully simulated version of the workflow.
    * It uses **mock data** for flights and hotels, making it easy to run without external API keys (other than OpenAI).
    * It demonstrates the logic flow without network dependencies.

* `langgraph_workflow_api.py`:
    * This version attempts to use **real APIs** (specifically Booking.com) for hotel searches.
    * It includes logic to fetch data from `booking.com` or RapidAPI, but falls back to mock data if API keys are missing or requests fail.

## Tech Stack

* **LangGraph**: Used to define the state machine (nodes and edges) that controls the workflow execution.
* **LangChain & OpenAI**: Used for the LLM components, likely for parsing user intent and generating natural language responses.
* **Python**: The implementation language.

## Summary

This project serves as study material or a proof-of-concept for building **multi-agent** or **stateful AI workflows** that can interact with external tools and human users.