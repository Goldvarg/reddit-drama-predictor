# Contributing to Reddit Drama Predictor

Thank you for your interest in contributing! This document provides guidelines for contributing to the project.

## How to Contribute

### Reporting Issues

- Check existing issues before creating a new one
- Use a clear and descriptive title
- Include steps to reproduce the problem
- Provide relevant code snippets or error messages
- Mention your Python version and OS

### Suggesting Enhancements

- Use a clear and descriptive title
- Provide a detailed description of the proposed enhancement
- Explain why this enhancement would be useful
- Include code examples if applicable

### Pull Requests

1. Fork the repository
2. Create a new branch (`git checkout -b feature/your-feature-name`)
3. Make your changes
4. Add tests if applicable
5. Update documentation as needed
6. Commit your changes (`git commit -m 'Add some feature'`)
7. Push to the branch (`git push origin feature/your-feature-name`)
8. Open a Pull Request

## Development Setup

```bash
# Clone your fork
git clone https://github.com/your-username/reddit-drama-predictor.git
cd reddit-drama-predictor

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install development dependencies
pip install pytest black flake8 mypy
```

## Code Style

- Follow PEP 8 style guidelines
- Use Black for code formatting: `black src/`
- Use type hints where appropriate
- Write docstrings for all functions and classes
- Keep functions focused and modular

## Testing

```bash
# Run tests
pytest tests/

# Run with coverage
pytest --cov=src tests/
```

## Documentation

- Update README.md if adding new features
- Add docstrings to all new functions/classes
- Update notebooks if changing core functionality
- Keep comments clear and concise

## Ideas for Contributions

Here are some areas where contributions would be especially valuable:

### Data Collection
- Add support for more subreddits
- Implement Pushshift API integration
- Add data validation and cleaning utilities

### Feature Engineering
- Implement more sophisticated NLP features
- Add user history analysis
- Create cross-subreddit features

### Modeling
- Implement deep learning models (BERT, transformers)
- Add ensemble methods
- Implement multi-task learning
- Add explainability (SHAP, LIME)

### Visualization
- Create interactive Plotly dashboards
- Add more temporal analysis plots
- Implement network analysis visualizations

### Deployment
- Build REST API with Flask/FastAPI
- Create Streamlit dashboard
- Add Docker support
- Create Chrome extension

### Testing & Documentation
- Add unit tests
- Improve code coverage
- Create video tutorials
- Write blog posts

## Code of Conduct

- Be respectful and inclusive
- Provide constructive feedback
- Focus on the code, not the person
- Help newcomers learn and grow

## Questions?

Feel free to open an issue with your question or reach out to the maintainers.

Thank you for contributing! 🎉
