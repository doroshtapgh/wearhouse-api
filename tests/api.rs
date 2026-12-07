use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;
use wearhouse_api::{
    app,
    config::{Config, EmbeddingModelConfig},
    state::AppState,
};

fn config() -> Config {
    Config {
        embedding_model: EmbeddingModelConfig {
            name: "test-model".into(),
            file: "test.onnx".into(),
            dimension: 2,
        },
        ..Config::default()
    }
}

async fn send(config: Config, request: Request<Body>) -> (StatusCode, Value) {
    let response = app(AppState::new(config)).oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let json = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, json)
}

fn get(path: &str) -> Request<Body> {
    Request::get(path).body(Body::empty()).unwrap()
}

fn post_json(path: &str, body: &Value) -> Request<Body> {
    Request::post(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

#[tokio::test]
async fn info_reports_the_models() {
    let (status, json) = send(Config::default(), get("/v1/info")).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["apiVersion"], "1");
    assert_eq!(json["embeddingModel"], "fashion-clip-int8");
    assert_eq!(json["embeddingDimension"], 512);
}

#[tokio::test]
async fn health_says_loading_until_models_exist() {
    let (status, json) = send(config(), get("/v1/health")).await;

    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(json["status"], "loading");
}

#[tokio::test]
async fn model_endpoints_answer_models_loading() {
    let request = Request::post("/v1/embed")
        .header("content-type", "image/png")
        .body(Body::from(vec![1u8, 2, 3]))
        .unwrap();
    let (status, json) = send(config(), request).await;

    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(json["error"]["code"], "MODELS_LOADING");
}

#[tokio::test]
async fn scores_candidates_in_order() {
    let body = json!({
        "selected": [{"id": "top", "type": "TOP", "vector": [1.0, 0.0]}],
        "candidates": [
            {"id": "jeans", "type": "BOTTOM", "vector": [0.0, 1.0]},
            {"id": "shorts", "type": "BOTTOM", "vector": [1.0, 0.0]}
        ]
    });

    let (status, json) = send(config(), post_json("/v1/score-compatibility", &body)).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["model"], "cosine-v1");
    assert_eq!(json["scores"][0]["id"], "jeans");
    assert_eq!(json["scores"][0]["score"], 0.0);
    assert_eq!(json["scores"][1]["id"], "shorts");
    assert_eq!(json["scores"][1]["score"], 1.0);
}

#[tokio::test]
async fn bad_json_uses_the_error_format() {
    let request = Request::post("/v1/score-compatibility")
        .header("content-type", "application/json")
        .body(Body::from("{not json"))
        .unwrap();
    let (status, json) = send(config(), request).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "BAD_REQUEST");

    let request = Request::post("/v1/score-compatibility")
        .body(Body::from("{}"))
        .unwrap();
    let (status, json) = send(config(), request).await;
    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert_eq!(json["error"]["code"], "UNSUPPORTED_MEDIA_TYPE");
}

#[tokio::test]
async fn too_many_candidates_is_too_large() {
    let candidate = json!({"id": "c", "type": "TOP", "vector": [1.0, 0.0]});
    let body = json!({
        "selected": [candidate],
        "candidates": [candidate, candidate, candidate]
    });
    let config = Config {
        max_candidates: 2,
        ..config()
    };

    let (status, json) = send(config, post_json("/v1/score-compatibility", &body)).await;

    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(json["error"]["code"], "TOO_LARGE");
}

#[tokio::test]
async fn api_key_is_required_when_configured_except_for_health() {
    let keyed = || Config {
        api_key: Some("secret".into()),
        ..config()
    };

    let (status, json) = send(keyed(), get("/v1/info")).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(json["error"]["code"], "UNAUTHORIZED");

    let with_key = Request::get("/v1/info")
        .header("x-api-key", "secret")
        .body(Body::empty())
        .unwrap();
    assert_eq!(send(keyed(), with_key).await.0, StatusCode::OK);

    assert_eq!(
        send(keyed(), get("/v1/health")).await.0,
        StatusCode::SERVICE_UNAVAILABLE
    );
}

#[tokio::test]
async fn unknown_paths_use_the_error_format() {
    let (status, json) = send(config(), get("/v2/nothing")).await;

    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(json["error"]["code"], "NOT_FOUND");
}
