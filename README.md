# boxctron-describes

A FastAPI microservice for generating descriptive information from images using AI vision models. Images can either be supplied as file URIs or as file uploads.

## Requirements

- Python 3.10 or higher
- Virtual environment (venv)

## Installation

### 1. Clone the repository

```bash
cd boxctron-describes
```

### 2. Create and activate virtual environment

```bash
python3 -m venv venv
source venv/bin/activate  # On macOS/Linux
# or
venv\Scripts\activate  # On Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy the example environment file and update with your API keys:

```bash
cp .env.example .env
```

Edit `.env` and add your API keys:
- `AZURE_OPENAI_API_KEY` - Your Azure OpenAI API key
- `AZURE_OPENAI_ENDPOINT` - Your Azure OpenAI endpoint URL
- `GOOGLE_API_KEY` - (Optional) Google Gemini API key
- `ANTHROPIC_API_KEY` - (Optional) Anthropic Claude API key

### 5. Configure Authentication

The service supports hybrid authentication with both API keys and HTTP Basic authentication.

**Authentication Settings:**
- `AUTH_ENABLED` - Set to `true` to enable authentication, `false` to disable (default: `true`)
- `API_KEYS` - Comma-separated list of valid API keys for service-to-service communication
- `AUTH_USERNAME` - Username for HTTP Basic authentication (for browser access)
- `AUTH_PASSWORD` - Password for HTTP Basic authentication

**Generate secure API keys:**
```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

**Example authentication configuration in `.env`:**
```bash
# Enable authentication
AUTH_ENABLED=true

# API keys for applications (comma-separated)
API_KEYS=AbCdEf123456_SecureKey1,XyZ789_SecureKey2

# HTTP Basic auth for browser access
AUTH_USERNAME=admin
AUTH_PASSWORD=your-secure-password
```

**Development/Testing:**
To disable authentication during development:
```bash
AUTH_ENABLED=false
```

## Running the Application

### Development Mode

```bash
python main.py
```

Or using uvicorn directly:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at:
- API: http://localhost:8000
- Interactive docs (Swagger UI): http://localhost:8000/docs
- Alternative docs (ReDoc): http://localhost:8000/redoc

### Production Mode

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

## API Endpoints

### Health Check

```bash
GET /health
```

Returns the health status of the service.

### Describe Image

```bash
### Upload Endpoint

```
POST /api/v1/describe/upload
```

Process an uploaded image file and return descriptive information.

**Parameters:**
- `file` (required): Uploaded image file (multipart/form-data)
- `context` (optional): Additional context to guide description

The filename and MIME type are automatically extracted from the uploaded file.

**Example with cURL (API Key):**

```bash
curl -X POST "http://localhost:8000/api/v1/describe/upload" \
  -H "X-API-Key: your-api-key-here" \
  -F "file=@/path/to/image.jpg" \
  -F "context=Product photo"
```

**Example with cURL (Basic Auth):**

```bash
curl -X POST "http://localhost:8000/api/v1/describe/upload" \
  -u username:password \
  -F "file=@/path/to/image.jpg" \
  -F "context=Product photo"
```

### URI Endpoint

```
POST /api/v1/describe/uri
```

Process an image from a URI (file://, http://, or https://) and return descriptive information.

**Parameters:**
- `uri` (required): URI to the image file
- `filename` (required): Name of the file
- `mimetype` (required): MIME type of the image
- `context` (optional): Additional context to guide description

**Example with cURL (API Key):**

```bash
curl -X POST "http://localhost:8000/api/v1/describe/uri" \
  -H "X-API-Key: your-api-key-here" \
  -H "Content-Type: application/json" \
  -d '{
    "uri": "https://example.com/image.jpg",
    "filename": "image.jpg",
    "mimetype": "image/jpeg",
    "context": "Product photo"
  }'
```

**Example with cURL (Basic Auth):**

```bash
curl -X POST "http://localhost:8000/api/v1/describe/uri" \
  -u username:password \
  -H "Content-Type: application/json" \
  -d '{
    "uri": "https://example.com/image.jpg",
    "filename": "image.jpg",
    "mimetype": "image/jpeg",
    "context": "Product photo"
  }'
```

## Baseline Evaluation

With the service running, evaluate fixture images (and available context) and compare them to matching baseline
responses from [boxctron-describes-fixtures](https://github.com/UNC-Libraries/boxctron-describes-fixtures):

Optional `context_json/<image filename>.json` files supply reference information to both
description generation and baseline comparison; missing files and empty objects are skipped.
Comparisons distinguish metadata-supported additions from unresolved conflicts with the
baseline, since neither metadata nor baseline descriptions are guaranteed to be correct.
Comparisons report `regressions`, neutral `notable_differences`, a summary, and a verdict;
they do not rank improvements or offset regressions against perceived benefits.

```bash
venv/bin/python evaluate_baseline.py --suffix baseline_check
```

Use `--limit` for a smaller smoke test, or provide a different fixtures project path:

```bash
venv/bin/python evaluate_baseline.py /path/to/fixtures --limit 2 --suffix smoke_test
```

Resume a prior run to retry only failed or missing descriptions and comparisons:

Successful comparisons are reused, so resuming generally does not re-evaluate them with
updated prompts or context. Legacy `improvements` fields are excluded from reused comparison
data without changing the saved files. Legacy `MIXED` verdicts are re-evaluated using the
saved descriptions, since that verdict is no longer supported.

```bash
venv/bin/python evaluate_baseline.py --resume output/20261030092816_smoke_test
```

The script uses `HOST`, `PORT`, `API_KEYS`, and `LITELLM_EVALUATION_*` from `.env`.
It writes generated responses, per-image comparisons, and an overall assessment beneath
`output/<run_id>/`.

## Field definitions

See [fields_definitions.md](fields_definitions.md) for definitions of the safety and review fields returned by the application.

## Running Tests

```bash
# Run all tests
pytest

# Run with coverage report
pytest --cov=app --cov-report=html

# Run specific test file
pytest tests/test_describe.py

# Run with verbose output
pytest -v
```

Test coverage report will be generated in `htmlcov/index.html`.

## Configuration

Configuration is managed through environment variables using `pydantic-settings`. Key settings include:

- **API Configuration**: App name, version, debug mode
- **Server Configuration**: Host, port
- **LLM Provider Keys**: Azure OpenAI, Google, Anthropic
- **LiteLLM Settings**: Model selection, temperature, max tokens
- **File Upload Settings**: Max size, allowed MIME types

See [.env.example](.env.example) for all available configuration options.

## License

See [LICENSE](LICENSE) for details.
