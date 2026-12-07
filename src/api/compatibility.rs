use axum::{Json, extract::State, extract::rejection::JsonRejection};
use serde::{Deserialize, Serialize};

use crate::{api::error::ApiError, state::AppState};

/// Name of the scoring method, reported in every answer.
pub const SCORING_MODEL: &str = "cosine-v1";

#[derive(Debug, Deserialize)]
pub struct ScoreRequest {
    pub selected: Vec<Item>,
    pub candidates: Vec<Item>,
}

#[derive(Debug, Deserialize)]
pub struct Item {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub vector: Vec<f32>,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct ScoreResponse {
    pub model: &'static str,
    pub scores: Vec<Score>,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct Score {
    pub id: String,
    pub score: f64,
}

/// POST /v1/score-compatibility: one score per candidate, in the order they were sent.
/// The server only scores; the app sorts.
pub async fn score(
    State(state): State<AppState>,
    body: Result<Json<ScoreRequest>, JsonRejection>,
) -> Result<Json<ScoreResponse>, ApiError> {
    let Json(request) = body?;
    let config = &state.config;
    if request.candidates.len() > config.max_candidates {
        return Err(ApiError::TooLarge(format!(
            "Send at most {} candidates at a time.",
            config.max_candidates
        )));
    }
    Ok(Json(score_items(
        &request,
        config.embedding_model.dimension,
    )?))
}

/// A candidate's score is its average cosine similarity to the selected items, from -1 to 1.
pub fn score_items(request: &ScoreRequest, dimension: usize) -> Result<ScoreResponse, ApiError> {
    if request.selected.is_empty() {
        return Err(ApiError::BadRequest(
            "Select at least one item first.".into(),
        ));
    }
    let selected = request
        .selected
        .iter()
        .map(|item| unit_vector(item, dimension))
        .collect::<Result<Vec<_>, _>>()?;

    let mut scores = Vec::with_capacity(request.candidates.len());
    for candidate in &request.candidates {
        let vector = unit_vector(candidate, dimension)?;
        let total: f64 = selected.iter().map(|picked| dot(picked, &vector)).sum();
        scores.push(Score {
            id: candidate.id.clone(),
            score: total / selected.len() as f64,
        });
    }
    Ok(ScoreResponse {
        model: SCORING_MODEL,
        scores,
    })
}

/// Checks one item and scales its vector to length 1, so the dot product is the cosine.
fn unit_vector(item: &Item, dimension: usize) -> Result<Vec<f64>, ApiError> {
    if item.id.trim().is_empty() || item.kind.trim().is_empty() {
        return Err(ApiError::BadRequest(
            "Every item needs an id and a type.".into(),
        ));
    }
    if item.vector.len() != dimension {
        return Err(ApiError::BadRequest(format!(
            "Item {:?} has {} numbers; expected {dimension}.",
            item.id,
            item.vector.len()
        )));
    }
    let values: Vec<f64> = item.vector.iter().map(|&v| f64::from(v)).collect();
    let length = values.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !length.is_finite() || length == 0.0 {
        return Err(ApiError::BadRequest(format!(
            "Item {:?} has an invalid vector.",
            item.id
        )));
    }
    Ok(values.into_iter().map(|v| v / length).collect())
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(id: &str, vector: &[f32]) -> Item {
        Item {
            id: id.into(),
            kind: "TOP".into(),
            vector: vector.to_vec(),
        }
    }

    fn request(selected: Vec<Item>, candidates: Vec<Item>) -> ScoreRequest {
        ScoreRequest {
            selected,
            candidates,
        }
    }

    #[test]
    fn score_is_the_average_cosine_to_the_selected_items() {
        let req = request(
            vec![item("hat", &[1.0, 0.0]), item("top", &[0.0, 1.0])],
            vec![
                item("same", &[2.0, 0.0]),
                item("between", &[1.0, 1.0]),
                item("opposite", &[-1.0, 0.0]),
            ],
        );

        let scores = score_items(&req, 2).unwrap().scores;

        assert_eq!(
            scores.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(),
            ["same", "between", "opposite"]
        );
        assert!((scores[0].score - 0.5).abs() < 1e-9);
        assert!((scores[1].score - 0.5f64.sqrt()).abs() < 1e-9);
        assert!((scores[2].score + 0.5).abs() < 1e-9);
    }

    #[test]
    fn no_candidates_gives_no_scores() {
        let scores = score_items(&request(vec![item("a", &[1.0, 0.0])], vec![]), 2)
            .unwrap()
            .scores;
        assert!(scores.is_empty());
    }

    #[test]
    fn rejects_bad_input() {
        let ok = || item("a", &[1.0, 0.0]);
        assert!(score_items(&request(vec![], vec![ok()]), 2).is_err());
        assert!(score_items(&request(vec![ok()], vec![item("b", &[1.0, 0.0, 0.0])]), 2).is_err());
        assert!(score_items(&request(vec![ok()], vec![item("b", &[0.0, 0.0])]), 2).is_err());
        assert!(score_items(&request(vec![ok()], vec![item("b", &[f32::NAN, 1.0])]), 2).is_err());
        assert!(score_items(&request(vec![ok()], vec![item(" ", &[1.0, 0.0])]), 2).is_err());
    }
}
