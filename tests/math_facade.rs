#![cfg(feature = "math")]

//! Facade wiring check for the `math` feature.

#[test]
fn math_module_is_available_without_root_name_collisions() {
    assert_eq!(numrust::math::exp(0.0), 1.0);
    assert_eq!(numrust::math::exp_f32(0.0), 1.0);
    assert_eq!(numrust::math::sqrt(9.0), 3.0);
    // The root ufunc-facing names remain accessible alongside the module.
    assert_eq!(numrust::math::power(2.0, 5.0), 32.0);
    assert_eq!(numrust::math::divmod(7.0, 3.0), (2.0, 1.0));
}
