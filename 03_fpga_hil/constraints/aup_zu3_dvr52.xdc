# Real Digital AUP-ZU3 (xczu3eg-sfvc784-2-e) PL Bank 65 (1.2V HP Bank) User LEDs
set_property -dict {PACKAGE_PIN AF5 IOSTANDARD LVCMOS12} [get_ports {pl_led[0]}]
set_property -dict {PACKAGE_PIN AE7 IOSTANDARD LVCMOS12} [get_ports {pl_led[1]}]
set_property -dict {PACKAGE_PIN AH2 IOSTANDARD LVCMOS12} [get_ports {pl_led[2]}]
set_property -dict {PACKAGE_PIN AE5 IOSTANDARD LVCMOS12} [get_ports {pl_led[3]}]

# Asynchronous human-visible status LEDs — exempt from synchronous output-delay timing checks
set_false_path -to [get_ports {pl_led[*]}]
