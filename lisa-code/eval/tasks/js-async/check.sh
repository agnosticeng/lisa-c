set -e
npm test --silent
mkdir -p hidden_t && cp "$1/hidden/hidden.test.js" hidden_t/ && sed -i '' 's#\.\./src/#../src/#' hidden_t/hidden.test.js
node --test hidden_t/
