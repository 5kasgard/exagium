// A failed observation is not evidence of worldwide novelty or impossibility.
// This classifier is deliberately finite, with an unknown fallback.
// Recovery suggestions are advisory: no action, authority or budget is granted.
export function diagnoseGap(error, reason) {
  let category="unclassified_failure", next="inspect_evidence";
  if(error==="unknown_capability"||error==="unavailable_capability"&&reason==="not_registered"){
    category="catalogue_gap";next="search_existing_capabilities";
  }else if(error==="unavailable_capability"&&reason==="retired"){
    category="known_retired";next="inspect_retirement_and_alternatives";
  }else if(error==="unavailable_capability"&&reason==="adapter_missing"){
    category="known_unavailable";next="inspect_adapter_and_authorization";
  }else if(["stale_catalog","stale_data","stale_record","stale_inventory","revision_required","digest_required","stale_revision"].includes(error)){
    category="observation_consistency";next="resolve_revision_or_restart";
  }else if(["invalid_arguments","invalid_or_fixed_arguments","invalid_pointer","invalid_limit","invalid_cursor","invalid_page","offset_out_of_range"].includes(error)){
    category="request_contract";next="inspect_contract_and_correct_request";
  }else if(["response_too_large","upstream_response_too_large","upstream_tree_incomplete","row_too_large"].includes(error)){
    category="representation_or_resource_limit";next="narrow_page_or_find_bulk_reader";
  }else if(["catalog_or_adapter_unavailable","source_revision_unavailable","source_or_query_unavailable","upstream_invalid_response","upstream_body_missing"].includes(error)){
    category="observation_unavailable";next="check_source_or_adapter";
  }else if(typeof error==="string"&&/^github_http_[0-9]{3}$/.test(error)){
    category="upstream_http_failure";next="check_access_availability_and_quota";
  }else if(["field_not_found","event_not_found"].includes(error)){
    category="record_or_field_not_observed";next="check_scope_identity_and_revision";
  }else if(["unsupported_format","unsupported_language","unsupported_operation","unsupported_computation"].includes(error)){
    category="reported_capability_gap";next="search_existing_capabilities";
  }
  return {category,next,novelty:"not_assessed",scope:"this interface observation",automatic_action:false};
}
