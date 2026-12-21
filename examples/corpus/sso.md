# Single sign-on

Single sign-on is available on the Business and Enterprise plans. Ledgerly supports SAML 2.0 and OpenID Connect.

## Setting up SAML

Create a new SAML application in your identity provider and paste the Ledgerly metadata URL from Settings, Security. Map the email attribute to NameID. The certificate your identity provider uses to sign assertions must be valid for at least 30 more days, or the setup page will refuse it.

## Enforcing SSO

When SSO is enforced, password sign-in is turned off for every member except workspace owners. Owners keep a password so they can recover access if the identity provider is down.

## Just-in-time provisioning

New people who sign in through your identity provider get an account automatically with the Viewer role. An admin can change the role afterwards. Just-in-time provisioning can be turned off if you prefer to invite people by hand.

## SCIM

SCIM 2.0 provisioning is available on the Enterprise plan only. Deactivating a user in your identity provider removes their access within 5 minutes and frees their seat.

## Troubleshooting

The most common SAML error is a clock difference between servers. Ledgerly accepts assertions issued up to 3 minutes in the future to allow for clock drift. An error that says the audience is invalid usually means the entity ID in your identity provider does not match the one shown in Settings, Security.
